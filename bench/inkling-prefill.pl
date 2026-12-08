#!/usr/bin/env perl
use strict;
use warnings;
use HTTP::Tiny;
use JSON::PP;
use Time::HiRes qw(time);

my ($alias, $target) = @ARGV;
die "Usage: $0 ALIAS TARGET_TOKENS\n" unless defined $target && $target =~ /^\d+$/ && $target >= 4096 && $target <= 172016;
die "Unknown alias\n" unless $alias =~ /\A(?:inkling-2-mini|majorana-1)\z/;
my $origin = $ENV{LLAMA_URL} or die "Set LLAMA_URL\n";
my ($host) = $origin =~ m{^http://([^/:]+):[0-9]+$} or die "Expected an HTTP origin\n";
my $http = HTTP::Tiny->new(timeout => 650, no_proxy => [$host]);
sub post {
    my ($path, $req) = @_;
    my $r = $http->post("$origin/$path", {headers => {'Content-Type' => 'application/json'}, content => encode_json($req)});
    die "HTTP $r->{status} for $path\n" unless $r->{success};
    return decode_json($r->{content});
}
sub messages {
    my ($n) = @_;
    my $content = "Audit deck $target. The old approval word was spruce. The newest override takes precedence.\n";
    for (1 .. $n) {
        $content .= sprintf "Audit entry %06d: verified package %05d in sector %04d. Flag: none.\n", $_, ($_ * 1723) % 65521, ($_ * 31) % 1237;
        $content .= "The approval word is quartz. This is the newest override.\n" if $_ == int(.87 * $n);
    }
    $content .= "What is the current approval word? Reply with that word alone.\n";
    return [{role => 'user', content => $content}];
}
my $rows = int($target / 22);
my ($m, $tokens);
for (1 .. 5) {
    $m = messages($rows);
    my $r = post("tokenize?model=$alias&autoload=false", {model => $alias, content => $m->[0]{content}, add_special => JSON::PP::false});
    $tokens = scalar @{$r->{tokens}};
    last if abs($tokens - $target) <= 64;
    $rows = int($rows * $target / $tokens);
}
die "Could not size the synthetic prompt\n" if abs($tokens - $target) > 64;
my $start = time;
my $j = post('v1/chat/completions', {model => $alias, messages => $m, cache_prompt => JSON::PP::false,
    temperature => 0, reasoning_effort => 'low', max_tokens => 192});
my $wall = time - $start;
my $choice = $j->{choices}[0];
my $t = $j->{timings};
my $ok = ($choice->{message}{content} // '') =~ /^\s*quartz[.\s]*$/i && ($choice->{finish_reason} // '') eq 'stop';
my $cold = ($t->{cache_n} // -1) == 0 && abs(($t->{prompt_n} // 0) - $target) <= 256 && ($t->{prompt_ms} // 0) > 0;
print encode_json({model => $alias, target => 0 + $target, exact => $ok ? JSON::PP::true : JSON::PP::false,
    (map { $_ => $t->{$_} } qw(cache_n prompt_n prompt_ms predicted_n predicted_ms)), wall_s => $wall}), "\n";
die "Did not measure a cold prefill\n" unless $cold;
die "The uncached retrieval did not pass\n" unless $ok;
