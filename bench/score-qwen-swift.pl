#!/usr/bin/env perl
# Run from the directory that contains scores.jsonl and the candidate functions.
use strict;
use warnings;
use JSON::PP;
use FindBin qw($Bin);

my %cases;
open my $scores, '<', 'scores.jsonl' or die $!;
while (<$scores>) {
    my $row = decode_json($_);
    my $key = join '-', @$row{qw(task seed budget)};
    die "Duplicate result: $key" if exists $cases{$key};
    $cases{$key} = $row;
}
die 'Expected 28 cases' unless keys(%cases) == 28;

sub test_lisp {
    my ($task, $key) = @_;
    open my $answer, '<', "$key.lisp" or die $!;
    my $pid = open my $out, '-|';
    die $! unless defined $pid;
    if (!$pid) {
        open STDIN, '<&', $answer or die $!;
        open STDERR, '>', '/dev/null' or die $!;
        exec '/bin/sh', "$Bin/check-qwen-swift.sh", $task or die $!;
    }
    my $ok = (<$out> // '') eq "passed\n";
    close $out or return 0;
    return $ok ? 1 : 0;
}

for my $budget (768, 1536) {
    my %total = (budget => $budget, passed => 0, failed => []);
    for my $seed (431, 827) {
        for my $task (qw(duplicates cache runs trace filter read header)) {
            my $key = "$task-$seed-$budget";
            my $r = $cases{$key} or die "Missing result: $key";
            my $pass = $task =~ /^(duplicates|cache|runs)$/
                ? $r->{stop} eq 'stop' && test_lisp($task, $key)
                : $r->{pass} // die "Missing verdict: $key";
            if ($pass) { ++$total{passed} } else { push @{$total{failed}}, $key }
            for my $field (qw(ms completion reasoning)) {
                die "Missing $field: $key" unless ($r->{$field} // '') =~ /^\d+$/;
                $total{$field} += $r->{$field};
            }
        }
    }
    print encode_json(\%total), "\n";
}
