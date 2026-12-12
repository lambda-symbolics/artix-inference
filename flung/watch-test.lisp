(require :asdf)
(asdf:load-system :yason)
(asdf:load-system :clinedi/posix)
(dolist (file '("tokenizer.lisp" "display.lisp" "watch.lisp"))
  (load (merge-pathnames file *load-truename*)))

(in-package #:flung-watch)

(defun parse-steps (settings &rest lines)
  "Return a recording of LINES under SETTINGS."
  (with-input-from-string (stream (format nil "~{~A~%~}" lines))
    (read-recording stream settings)))

(let* ((settings (make-settings :steps 2 :width 2 :budget 3))
       (run (parse-steps settings "step 0 1 151645 9" "step 0 2 7 9"
                         "step 2 1 5" "step 2 2 6" "7 9 6"))
       (frames (recording-frames run)))
  (assert (equal '(7 9 6) (recording-reply run)))
  (assert (equal '(7 9) (frame-prefix (aref frames 2))))
  (assert (null (frame-previous (aref frames 2))))
  (assert (equal '(5) (frame-previous (aref frames 3))))
  (dolist (lines '(("step 0 1 8 9" "step 0 2 8 151645" "7")
                   ("step 0 1 8 9" "step 2 1 7" "step 2 2 7" "8 9 7")
                   ("step 0 1 8 9" "step 0 2 8 9" "step 1 1 7 9" "step 1 2 7 9" "8 9 7 9")
                   ("step 0 2 8 151645" "8")
                   ("step 0 1 8 151936" "step 0 2 8 151645" "8")
                   ("step 0 1 7" "step 0 2 8 151645" "8")
                   ("step 0 1 8 9" "step 0 2 8 151645")))
    (assert (handler-case (progn (apply #'parse-steps settings lines) nil)
              (watch-error () t)))))

(let* ((settings (make-settings :budget 2))
       (run (parse-steps settings "step 0 1 151645 4" "step 0 2 151645 4"
                         "step 0 3 151645 4" "step 0 4 151645 4" "step 0 5 151645 4" "")))
  (assert (null (recording-reply run)))
  (assert (every (lambda (frame) (= 5 (frame-steps frame))) (recording-frames run))))

(assert (every #'temperature-p '(".05" "0.3" "1" "1.00")))
(assert (notany #'temperature-p '("." "0.049" "1.01" "0..2" "1e0")))
(write-line "FLUNG viewer checks passed.")
