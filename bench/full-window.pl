#!/usr/bin/env perl
# Run inside a fresh, reserved worker trial directory. Send only synthetic ledgers.
use strict; use warnings;
use JSON::PP;
use HTTP::Tiny;
use Time::HiRes qw(time);
my ($a,$b)=@ARGV;
my $url=$ENV{LLAMA_URL} or die 'set LLAMA_URL';
my $http=HTTP::Tiny->new(timeout=>350,no_proxy=>[($url =~ m{://([^:/]+)})]);
sub load_json { open my $f,'<',$_[0] or die $!; local $/; decode_json(<$f>) }
my $A=load_json($a); my $B=load_json($b);
my $count_backend = $ENV{COUNT_BACKEND_SAMPLING};
die 'set COUNT_BACKEND_SAMPLING to 0 or 1' if defined($count_backend) && $count_backend !~ /\A[01]\z/;
$|=1;
sub send_chat {
    my ($id,$req,$word)=@_;
    my $start=time; my $r=$http->post("$url/v1/chat/completions",{headers=>{'Content-Type'=>'application/json'},content=>encode_json($req)});
    my $wall=time-$start; die "HTTP $r->{status} on $id" unless $r->{success};
    my $j=decode_json($r->{content}); my $c=$j->{choices}[0]; my $v=$j->{timings};
    open my $f,'>',"$id.reply" or die $!; print {$f} $r->{content}; close $f;
    my $ans=$c->{message}{content}//''; $ans=~s/^\s+|[.\s]+$//g; $ans=~s/\s//g if $id eq 'A-count';
    my $ok=lc($ans) eq $word && $c->{finish_reason} eq 'stop';
    print encode_json({id=>$id,correct=>$ok?JSON::PP::true:JSON::PP::false,stop=>$c->{finish_reason},wall_s=>$wall,total=>$j->{usage}{prompt_tokens},timings=>$v}),"\n";
    die "incorrect $id" unless $ok;
    die 'not a cold 172016-token prefill' if $id eq 'A1' && ($v->{prompt_n}!=172016 || $v->{cache_n}!=0);
    die 'different B fixture' if $id eq 'B1' && $j->{usage}{prompt_tokens}!=78189;
    die "lost state: $id" if $id=~/^(A2|B2|A-count)$/ && $v->{cache_n}<.95*$j->{usage}{prompt_tokens};
    push @{$req->{messages}},$c->{message};
}
my $follow='What was our approval word? Reply with that word alone.';
send_chat('A1',$A,'amberlark'); send_chat('B1',$B,'bluejay');
for my $turn (['A2',$A,'amberlark'],['B2',$B,'bluejay']) {
    push @{$turn->[1]{messages}},{role=>'user',content=>$follow}; send_chat(@$turn);
}
push @{$A->{messages}},{role=>'user',content=>'List the integers 1 through 80 inclusive, in order, separated by commas. Output only the numbers.'};
$A->{max_tokens}=2048;
if (defined $count_backend) {
    $A->{backend_sampling} = $count_backend eq '1' ? JSON::PP::true : JSON::PP::false;
}
send_chat('A-count',$A,join(',',1..80));
