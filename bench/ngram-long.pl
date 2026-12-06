#!/usr/bin/env perl
# Measure greedy generation with a long synthetic ledger shared across requests.
use strict;
use warnings;
use HTTP::Tiny;
use JSON::PP;
use Time::HiRes qw(time);

my ($fixture) = @ARGV;
die "usage: $0 LONG_LEDGER.json\n" unless @ARGV == 1;
my $url = $ENV{LLAMA_URL} or die 'set LLAMA_URL';
my $http = HTTP::Tiny->new(timeout => 250, no_proxy => [($url =~ m{://([^:/]+)})]);
open my $input, '<', $fixture or die $!;
my $prefix = decode_json(do { local $/; <$input> });
close $input;
$| = 1;

my @tasks = (
    ['retrieve', undef],
    ['count', 'List the integers 1 through 80 inclusive, in order, separated by commas. Output only the numbers.'],
    ['code', 'Write a standalone POSIX shell script that accepts a filename, reports the number of nonempty lines, and exits nonzero on invalid input. Include usage and test examples in comments. Ignore the ledger for this task. Output only the script.'],
    ['prose', 'Ignore the ledger. Write a plain-language explanation of why the Moon has phases. Include two analogies, one common misconception and a short observation exercise. Write 250 to 350 words.'],
);

my $retrieval;
for my $task (@tasks) {
    my ($id, $instruction) = @$task;
    my @messages = map { +{%$_} } @{$prefix->{messages}};
    if ($id eq 'count') {
        push @messages, $retrieval, {role => 'user', content => $instruction};
    } elsif (defined $instruction) {
        die 'fixture must end in a user message' unless $messages[-1]{role} eq 'user';
        my $ledger = $messages[-1]{content};
        $ledger =~ s/\n[^\n]*\z// or die 'expected a ledger followed by an instruction';
        $messages[-1]{content} = "$ledger\n\n$instruction";
    }
    my $request = {
        %$prefix, messages => \@messages, stream => JSON::PP::false, temperature => 0,
        seed => 42, max_tokens => 1024, cache_prompt => JSON::PP::true,
    };
    my $start = time;
    my $res = $http->post("$url/v1/chat/completions", {
        headers => {'Content-Type' => 'application/json'}, content => encode_json($request),
    });
    die "HTTP $res->{status} on $id" unless $res->{success};
    my $wall = time - $start;
    my $json = decode_json($res->{content});
    my $choice = $json->{choices}[0];
    my $timings = $json->{timings};
    my $total = $json->{usage}{prompt_tokens};
    my $answer = $choice->{message}{content} // '';
    my $attempted = $timings->{draft_n} // 0;
    my $accepted = $timings->{draft_n_accepted} // 0;
    die "unexpected counters on $id" unless $accepted <= $attempted && $timings->{predicted_n} > 0 && length($answer);
    die "unexpected context length on $id" unless $total >= 170000 && $total + $timings->{predicted_n} <= 176128;
    my $exact;
    if ($id eq 'retrieve') {
        die 'expected cold prefill' unless $timings->{cache_n} == 0 && $timings->{prompt_n} == 172016;
        (my $word = lc $answer) =~ s/^\s+|[.\s]+$//g;
        die 'incorrect retrieval' unless $word eq 'amberlark' && $choice->{finish_reason} eq 'stop';
        $retrieval = $choice->{message};
        $exact = JSON::PP::true;
    } else {
        die "no warm prefix on $id" unless $timings->{cache_n} >= 0.95 * $total;
        if ($id eq 'count') {
            (my $numbers = $answer) =~ s/\s+//g;
            $exact = $numbers eq join(',', 1..80) && $choice->{finish_reason} eq 'stop'
                ? JSON::PP::true : JSON::PP::false;
        }
    }
    open my $output, '>', "$id.reply" or die $!;
    print {$output} $res->{content};
    close $output;
    print encode_json({id => $id, prompt_total => $total, timings => $timings,
        draft_attempted => $attempted, draft_accepted => $accepted, wall_s => $wall,
        finish => $choice->{finish_reason}, visible_chars => length($answer), exact => $exact}), "\n";
}
