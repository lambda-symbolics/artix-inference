#!/usr/bin/env perl
# Full chat histories, five independent prefixes, one slot. Only timings leave the client.
use strict; use warnings;
use HTTP::Tiny;
use JSON::PP;
my $url = $ENV{LLAMA_URL} or die 'set LLAMA_URL';
my $mode = shift // 'retain';
die 'expected retain, evict or size' unless $mode =~ /^(retain|evict|size)$/;
my $http = HTTP::Tiny->new(timeout=>90, no_proxy=>[($url =~ m{://([^:/]+)})]);
my @words = qw(maple willow amber cedar elm);
my %history;
my $json = JSON::PP->new->canonical;
my %last_hit;
$| = 1;
for my $id ($mode eq 'size' ? qw(A B C) : qw(A B C A D E A B)) {
    sleep($ENV{IDLE_S} // 0) if $id eq 'A' && keys(%history) == 3;
    my $word = $words[ord($id)-ord('A')];
    my $seen = exists $history{$id};
    my $h = $history{$id} //= [];
    my $prefix = $seen ? '' : "$id\n" . join("\n",map {"$id shelf is ready."} 1..900) . "\nOur marker is $word.\n";
    push @$h, {role=>'user',content=>$prefix.'Repeat our marker. Give just the word.'};
    my $r = $http->post("$url/v1/chat/completions", {headers=>{'Content-Type'=>'application/json'}, content=>$json->encode({model=>'qwen4-35b-a3b',messages=>$h,temperature=>0,reasoning_effort=>'low',max_tokens=>384})});
    die "$id HTTP $r->{status}" unless $r->{success};
    my $j = $json->decode($r->{content}); my $c = $j->{choices}[0]; my $t = $j->{timings};
    die "$id wrong answer" unless $c->{finish_reason} eq 'stop' && ($c->{message}{content}//'') =~ /^\s*\Q$word\E[.\s]*$/i;
    my $total = $j->{usage}{prompt_tokens}; my $warm = $t->{cache_n} > .95*$total;
    my $expect = $seen && !($mode eq 'evict' && $id eq 'B');
    print $json->encode({id=>$id,turn=>1+int(@$h/2),total=>$total,cached=>$t->{cache_n},new=>$t->{prompt_n},prefill_ms=>$t->{prompt_ms},correct=>JSON::PP::true}),"\n";
    die "unexpected cache result for $id" if $expect != $warm || (!$expect && $t->{cache_n}>.10*$total);
    die "restored an older state for $id" if $warm && exists $last_hit{$id} && $t->{cache_n} <= $last_hit{$id};
    $last_hit{$id} = $t->{cache_n} if $warm;
    push @$h,$c->{message};
}
