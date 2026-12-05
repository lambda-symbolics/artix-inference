#!/usr/bin/env perl
# Shared header, twenty advancing user boundaries, then a different task and return.
use strict;
use warnings;
use JSON::PP;
use HTTP::Tiny;
my $url = $ENV{LLAMA_URL} or die 'set LLAMA_URL';
my $http = HTTP::Tiny->new(timeout => 120, no_proxy => [($url =~ m{://([^:/]+)})]);
my $json = JSON::PP->new->canonical;
my $tools = [{type=>'function',function=>{name=>'catalog_lookup',description=>'Read a synthetic catalogue row.',parameters=>{type=>'object',properties=>{row=>{type=>'integer'}},required=>['row']}}}];
my $system = {role=>'system', content=>"Reply with the requested marker, without tools.\n" . join("\n", map {"Shared catalogue record $_ is filed."} 1..2200)};
sub user_msg { return {role=>'user',content=>$_[0]} }
sub send_chat {
    my ($id,$messages,$word) = @_;
    my $r = $http->post("$url/v1/chat/completions", {headers=>{'Content-Type'=>'application/json'},content=>$json->encode({model=>'qwen4-35b-a3b',messages=>$messages,tools=>$tools,temperature=>0,reasoning_effort=>'low',max_tokens=>96})});
    die "$id HTTP $r->{status}" unless $r->{success};
    my $j = $json->decode($r->{content}); my $c=$j->{choices}[0]; my $t=$j->{timings};
    die "$id wrong answer" unless $c->{finish_reason} eq 'stop' && $c->{message}{content} =~ /^\s*\Q$word\E[.\s]*$/i;
    print $json->encode({id=>$id,answer=>$word,total=>$j->{usage}{prompt_tokens},cached=>$t->{cache_n},new=>$t->{prompt_n},ms=>$t->{prompt_ms}}),"\n";
    return $c->{message};
}
my @a=($system,user_msg('My private marker is maple. Repeat my marker.'));
push @a, send_chat('A0',\@a,'maple');
for my $turn (1..20) {
    push @a, user_msg(join("\n",map {"Ledger A turn $turn, entry $_."} 1..90)."\nWhat is my private marker? Reply with one word.");
    push @a, send_chat("A$turn",\@a,'maple');
}
my @b=($system,user_msg("My private marker is willow.\n".join("\n",map {"Separate task B, entry $_."} 1..650)."\nRepeat my marker. Reply with one word."));
push @b, send_chat('B0',\@b,'willow');
push @a, user_msg('Repeat my private marker.'); send_chat('A-return',\@a,'maple');
push @b, user_msg('Repeat my private marker.'); send_chat('B-return',\@b,'willow');
