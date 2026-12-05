#!/usr/bin/env perl
# Compare a fixed greedy generation on clean draft/no-draft workers.
use strict;
use warnings;
use HTTP::Tiny;
use JSON::PP;
my $url=$ENV{LLAMA_URL} or die 'set LLAMA_URL';
my $http=HTTP::Tiny->new(timeout=>90,no_proxy=>[($url =~ m{://([^:/]+)})]);
my $req={model=>'qwen4-35b-a3b',messages=>[{role=>'user',content=>'List the integers 1 through 80 inclusive, in order, separated by commas. Output only the numbers.'}],reasoning_effort=>'low',temperature=>0,max_tokens=>2048};
my $r=$http->post("$url/v1/chat/completions",{headers=>{'Content-Type'=>'application/json'},content=>encode_json($req)});
die "HTTP $r->{status}" unless $r->{success};
my $j=decode_json($r->{content}); my $c=$j->{choices}[0]; my $ans=$c->{message}{content};
$ans =~ s/\s+//g;
my $ok=($ans eq join(',',1..80) && $c->{finish_reason} eq 'stop');
print encode_json({correct=>$ok?JSON::PP::true:JSON::PP::false,stop=>$c->{finish_reason},timings=>$j->{timings}}),"\n";
die 'incorrect sequence' unless $ok;
