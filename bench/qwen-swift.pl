#!/usr/bin/env perl
# Use a private loopback router and a fresh directory for each decoder.
use strict;
use warnings;
use HTTP::Tiny;
use JSON::PP;
use Time::HiRes qw(time);

umask 0077;
$| = 1;
my $url = $ENV{LLAMA_URL} // '';
die 'Expected a loopback URL' unless $url =~ m{\Ahttp://127\.0\.0\.1:[0-9]+\z};
my $http = HTTP::Tiny->new(timeout => 120, no_proxy => ['127.0.0.1']);
my $json = JSON::PP->new->canonical->utf8;
my $model = 'qwen4-35b-a3b';
my $lisp = 'Reply with one portable Common Lisp defun in CL-USER, without Markdown or prose. Use only ANSI Common Lisp. ';
my @tasks = (
    ['duplicates', $lisp . 'Write (defun repeated (xs) ...) for a proper list. Return a fresh list of the items that occur at least twice, once each, in order of FIRST occurrence. Compare by EQUAL. NIL is a valid item. Do not modify the input. Use expected linear time.'],
    ['cache', $lisp . 'Fix (defun cached (table key thunk) (or (gethash key table) (setf (gethash key table) (funcall thunk)))). A hit must return the stored value and T even for NIL. On a miss call thunk once, cache only its primary value and return that value and NIL. Propagate errors without inserting a key.'],
    ['runs', $lisp . 'Write (defun runs (xs) ...) for a proper list. Return a fresh list of dotted pairs (element . count), one per maximal consecutive run of EQUAL items, in input order. Allow NIL and lists as items. Do not mutate the input. Use linear time and bounded stack space.'],
    ['trace', 'In ANSI Common Lisp, what list does this form return? Print just the list in uppercase using single spaces. (let ((x 1) (log nil)) (declare (special x)) (flet ((note () (push x log))) (note) (catch :done (let ((x 2)) (declare (special x)) (unwind-protect (let ((x 3)) (declare (special x)) (note) (throw :done nil)) (note)))) (note) log))', '(1 2 3 1)'],
    ['filter', 'Records are (id owner state cost): (17 Jo open 4) (8 Jo open 3) (14 Lu open 1) (11 Jo shut 1) (23 Jo open 4) (4 Jo open 8) (16 Jo open 3). Select Jo open records with cost at most 4. Sort by cost ascending, breaking ties by descending id. Return only the ids as a JSON array with no spaces.', '[16,8,23,17]'],
    ['read', 'Use resource.read once on workspace:AGENTS.md with start-line 22 and line-count 1. Return just the file line verbatim. No other tools or edits.', '## Autolith client', 22],
    ['header', 'Read only the first line of workspace:AGENTS.md using resource.read exactly once. Set start-line and line-count explicitly. Return only the heading without its leading hash and space.', 'Repository guidelines', 1],
);
my $read = {type => 'function', function => {name => 'resource.read', description => 'Read lines of a workspace file.',
    parameters => {type => 'object', properties => {uri => {type => 'string'}, 'start-line' => {type => 'integer'}, 'line-count' => {type => 'integer'}}, required => [qw(uri start-line line-count)]}}};

sub post {
    my ($path, $body) = @_;
    my $r = $http->post("$url/$path?autoload=false", {
        headers => {'Content-Type' => 'application/json'}, content => $json->encode($body)});
    die "$path: HTTP $r->{status}" unless $r->{success};
    return $json->decode($r->{content});
}

sub turn {
    my ($req, $stats) = @_;
    my $start = time;
    my $r = post('v1/chat/completions', $req);
    $stats->{ms} += int(1000 * (time - $start));
    $stats->{completion} += $r->{usage}{completion_tokens} // die 'Missing completion count';
    my $choice = $r->{choices}[0];
    my $text = $choice->{message}{reasoning_content} // '';
    if (length $text) {
        my $j = post('tokenize', {model => $model, content => $text, add_special => JSON::PP::false});
        $stats->{reasoning} += scalar @{$j->{tokens}};
    }
    return $choice;
}

sub run_case {
    my ($case, $seed, $budget) = @_;
    my ($name, $prompt, $expected, $line) = @$case;
    my $stats = {task => $name, seed => $seed, budget => $budget, reasoning => 0, ms => 0, completion => 0};
    my $req = {model => $model, seed => $seed, reasoning_effort => 'low', reasoning_budget_tokens => $budget,
               max_tokens => 2304, messages => [{role => 'user', content => $prompt}]};
    $req->{tools} = [$read] if $line;
    my $choice = turn($req, $stats);
    if ($line) {
        my $calls = $choice->{message}{tool_calls} // [];
        my $call = $calls->[0];
        my $args = eval { $json->decode($call->{function}{arguments}) };
        my $want = {uri => 'workspace:AGENTS.md', 'start-line' => $line, 'line-count' => 1};
        $stats->{call} = ($choice->{finish_reason} eq 'tool_calls' && @$calls == 1 && $call->{id}
            && $call->{function}{name} eq 'resource.read' && $json->encode($args) eq $json->encode($want)) ? 1 : 0;
        if ($stats->{call}) {
            my $text = $line == 1 ? '# Repository guidelines' : '## Autolith client';
            push @{$req->{messages}}, $choice->{message}, {role => 'tool', tool_call_id => $call->{id},
                content => "URI: workspace:AGENTS.md\nVisible lines: $line-$line of 80\nContent:\n$line:001A  $text"};
            $choice = turn($req, $stats);
        }
    }
    my $answer = $choice->{message}{content} // '';
    $answer =~ s/\A\s+|\s+\z//g;
    $stats->{stop} = $choice->{finish_reason};
    if (defined $expected) {
        $stats->{pass} = ($stats->{stop} eq 'stop' && ($stats->{call} // 1) && $answer eq $expected) ? 1 : 0;
    } else {
        # Save only the proposed function for a separate, isolated evaluator.
        my $path = "$name-$seed-$budget.lisp";
        die 'Refusing to overwrite an answer' if -e $path;
        open my $out, '>:encoding(UTF-8)', $path or die $!;
        print {$out} $answer, "\n";
        close $out or die $!;
    }
    print $json->encode($stats), "\n";
}

for my $seed (431, 827) {
    for my $budget ($seed == 431 ? (768, 1536) : (1536, 768)) {
        run_case($_, $seed, $budget) for @tasks;
    }
}
