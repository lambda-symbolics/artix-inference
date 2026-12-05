#!/usr/bin/env perl
use strict; use warnings;
use HTTP::Tiny; use JSON::PP;
my $url=$ENV{LLAMA_URL} or die 'set LLAMA_URL';
my $http=HTTP::Tiny->new(timeout=>40,no_proxy=>[($url =~ m{://([^:/]+)})]);
open my $f,'<',$ARGV[0] or die $!; local $/; my $req=decode_json(<$f>);
sub turn { my $r=$http->post("$url/v1/chat/completions",{headers=>{'Content-Type'=>'application/json'},content=>encode_json($req)}); die "HTTP $r->{status}" unless $r->{success}; decode_json($r->{content})->{choices}[0] }
my $c=turn(); my $calls=$c->{message}{tool_calls}; die 'expected one call' unless $c->{finish_reason} eq 'tool_calls' && @$calls==1;
my $call=$calls->[0]; die 'wrong tool or ticket' unless $call->{function}{name} eq 'ticket_lookup' && decode_json($call->{function}{arguments})->{id}==37;
push @{$req->{messages}},$c->{message},{role=>'tool',tool_call_id=>$call->{id},content=>'{"label":"silverwillow"}'};
$c=turn(); die 'failed to use tool result' unless $c->{finish_reason} eq 'stop' && $c->{message}{content}=~/\bsilverwillow\b/i;
print encode_json({ticket=>37,correct=>JSON::PP::true}),"\n";
