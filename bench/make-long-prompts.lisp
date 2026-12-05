;;; Print the original near-full Qwen retrieval prompt to standard output.
(let ((n 7380)
      (trees #("willow" "beech" "birch" "cherry" "ash" "spruce" "elm"))
      (states #("open" "assigned" "tested" "closed" "merged")))
  (format t "Audit these project records. An override can be anywhere. Find the override for build cedar and report its approval word at the end.~%")
  (dotimes (i n)
    (when (= i (floor n 3))
      (format t "OVERRIDE: Build cedar has approval word amberlark. This supersedes its older entries.~%"))
    (format t "Entry ~D: build ~A, ticket ~D, state ~A.~%" i
            (aref trees (mod (+ (* 13 i) (floor i 11)) 7))
            (mod (* (1+ i) 6173) 909091)
            (aref states (mod (+ (* 7 i) (floor i 19)) 5))))
  (write-string "What is the approval word for build cedar? Reply with that word only."))
