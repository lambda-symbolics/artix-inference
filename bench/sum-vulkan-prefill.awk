# Sum operation groups from complete Vulkan timing blocks. The unit is microseconds.
/^Vulkan Timings:$/ { if (inside) invalid = 1; inside = 1; next }
inside && /^Total time: / { blocks++; inside = 0; next }
inside && /: [0-9]+ x .* us = .* us/ {
    label = $0
    sub(/: [0-9]+ x .*$/, "", label)
    row = substr($0, length(label) + 3)
    count[label] += row + 0
    sub(/^.* us = /, "", row)
    elapsed[label] += row + 0
}
END {
    if (invalid || !blocks || inside || !length(elapsed)) exit 1
    for (label in elapsed) printf "%.3f\t%d\t%s\n", elapsed[label], count[label], label
}