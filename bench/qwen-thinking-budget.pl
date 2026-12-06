#!/usr/bin/env perl
use strict;
use warnings;
use HTTP::Tiny;
use JSON::PP;
use FindBin qw($Bin);
use Time::HiRes qw(time);

my $url = $ENV{LLAMA_URL} or die 'Set LLAMA_URL';
my ($host) = $url =~ m{\Ahttp://([^:/]+):8080\z};
die 'Expected the WireGuard server origin' unless defined $host;
my $http = HTTP::Tiny->new(timeout => 80, no_proxy => [$host]);
my $json = JSON::PP->new->canonical;
my $model = 'qwen4-35b-a3b';

sub post {
    my ($path, $request) = @_;
    my $r = $http->post("$url/$path", {
        headers => {'Content-Type' => 'application/json'},
        content => $json->encode($request),
    });
    die "$path: HTTP $r->{status}\n" unless $r->{success};
    return $json->decode($r->{content});
}

sub text_tokens {
    my ($text) = @_;
    return 0 unless defined $text && length $text;
    my $r = post('tokenize?autoload=false', {model => $model, content => $text, add_special => JSON::PP::false});
    return scalar @{$r->{tokens}};
}

sub turn {
    my ($request) = @_;
    my $start = time;
    my $r = post('v1/chat/completions?autoload=false', $request);
    my $ms = int(1000 * (time - $start));
    my $choice = $r->{choices}[0];
    my $m = $choice->{message};
    return ($choice, {
        finish => $choice->{finish_reason},
        reasoning_text_tokens => text_tokens($m->{reasoning_content}),
        answer_text_tokens => text_tokens($m->{content}),
        completion_tokens => $r->{usage}{completion_tokens},
        wall_ms => $ms,
    });
}

sub exact_answer {
    my ($choice, $answer) = @_;
    return $choice->{finish_reason} eq 'stop'
        && ($choice->{message}{content} // '') =~ /\A\s*\Q$answer\E\s*\z/;
}

my %base = (model => $model, reasoning_effort => 'low', seed => 431, max_tokens => 1024);
my $mode = shift // '';
die "Usage: $0 answers|ticket [default|BUDGET ...]\n"
    unless $mode =~ /\A(?:answers|ticket)\z/ && !grep { !/\A(?:default|[1-9][0-9]{0,3})\z/ } @ARGV;
my @budgets = @ARGV ? map { $_ eq 'default' ? undef : 0 + $_ } @ARGV : (undef, 64, 128);
my $passed = 1;

if ($mode eq 'answers') {
    my @cases = (
        ['arithmetic', 'Compute 427 * 36 + 215. Check the result using a different decomposition. Reply with only the integer, no commas.', 15587],
        ['retrieval', 'Records (ticket, label, owner): (17, quartz, Lina), (94, maple, Omar), (32, tide, Lina), (61, maple, Lina), (48, tide, Omar). Find the ticket with both label maple and owner Lina. Reply with only the ticket number.', 61],
    );
    for my $case (@cases) {
        my ($name, $prompt, $answer) = @$case;
        for my $budget (@budgets) {
            my %request = (%base, messages => [{role => 'user', content => $prompt}]);
            $request{reasoning_budget_tokens} = $budget if defined $budget;
            my ($choice, $stats) = turn(\%request);
            my $ok = exact_answer($choice, $answer);
            $passed &&= $ok;
            print $json->encode({test => $name, budget => $budget, %$stats,
                exact => $ok ? JSON::PP::true : JSON::PP::false}), "\n";
        }
    }
} else {
    open my $fixture, '<', "$Bin/qwen-low-tool.request.json" or die "Open ticket fixture: $!";
    my $body = do { local $/; <$fixture> };
    close $fixture;
    for my $budget (@budgets) {
        my %request = (%{$json->decode($body)}, %base);
        delete $request{temperature};
        $request{reasoning_budget_tokens} = $budget if defined $budget;
        my ($first, $call_stats) = turn(\%request);
        my $calls = $first->{message}{tool_calls} // [];
        my $last_stats;
        my $ok = 0;
        if ($first->{finish_reason} eq 'tool_calls' && @$calls == 1) {
            my $call = $calls->[0];
            my $function = $call->{function};
            my $args = eval { $json->decode($function->{arguments}) };
            if ($call->{id} && $function->{name} eq 'ticket_lookup' && ref($args) eq 'HASH'
                    && ($args->{id} // '') eq '37') {
                push @{$request{messages}}, $first->{message},
                    {role => 'tool', tool_call_id => $call->{id}, content => '{"label":"silverwillow"}'};
                my $last;
                ($last, $last_stats) = turn(\%request);
                $ok = $last->{finish_reason} eq 'stop'
                    && ($last->{message}{content} // '') =~ /\bsilverwillow\b/i;
            }
        }
        $passed &&= $ok;
        print $json->encode({test => 'ticket', budget => $budget, call => $call_stats, answer => $last_stats,
            exact => $ok ? JSON::PP::true : JSON::PP::false}), "\n";
    }
}
exit($passed ? 0 : 1);