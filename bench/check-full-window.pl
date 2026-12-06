#!/usr/bin/env perl
use strict;
use warnings;
use JSON::PP;

@ARGV == 1 or die "Usage: perl $0 TRIAL_DIRECTORY\n";
my ($run) = @ARGV;
die "The resource guard stopped the trial\n" if -e "$run/abort";
open my $f, '<', "$run/results.jsonl" or die "Cannot read results.jsonl: $!\n";
my @rows = map { decode_json($_) } <$f>;
my @turns = (
    ['A1', 172016, 0],
    ['B1', 78176, 13],
    ['A2', 23],
    ['B2', 23],
    ['A-count'],
);
die "Wrong number of turns\n" unless @rows == @turns;
for my $i (0 .. $#turns) {
    my ($id, $new, $cached) = @{$turns[$i]};
    my $row = $rows[$i];
    die "Failed turn $id\n" unless ($row->{id} // '') eq $id &&
        JSON::PP::is_bool($row->{correct}) && $row->{correct} && ($row->{stop} // '') eq 'stop';
    my $t = $row->{timings};
    if (defined $new) {
        die "Wrong new token count for $id\n" unless ($t->{prompt_n} // -1) == $new;
    }
    if (defined $cached) {
        die "Wrong cached token count for $id\n" unless ($t->{cache_n} // -1) == $cached;
    } else {
        my $total = $row->{total} // 0;
        die "Lost cached state for $id\n" unless $total > 0 && ($t->{cache_n} // 0) >= 0.95 * $total;
    }
}
open my $tool, '<', "$run/tool.json" or die "Cannot read tool.json: $!\n";
my $ticket = decode_json(do { local $/; <$tool> });
die "Tool round trip failed\n" unless JSON::PP::is_bool($ticket->{correct}) &&
    $ticket->{correct} && ($ticket->{ticket} // -1) == 37;
print "The exact retrievals, count and ticket passed.\n";
