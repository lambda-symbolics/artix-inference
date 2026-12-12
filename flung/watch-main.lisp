(require :asdf)
(asdf:load-system :yason)
(asdf:load-system :clinedi/posix)

(dolist (file '("tokenizer.lisp" "display.lisp" "watch.lisp"))
  (load (merge-pathnames file *load-truename*)))

(in-package #:flung-watch)

(defun main (arguments)
  "Run the terminal viewer with the tokenizer named by FLUNG_TOKENIZER."
  (cond ((equal arguments '("--help"))
         (write-line "Usage: flung-watch [--demo]")
         (help))
        ((and arguments (not (equal arguments '("--demo"))))
         (fail "Usage: flung-watch [--demo]"))
        ((not (and (interactive-stream-p *standard-input*)
                   (interactive-stream-p *standard-output*)))
         (fail "Run flung-watch in a terminal."))
        (t (let ((file (or (uiop:getenv "FLUNG_TOKENIZER")
                           (fail "Set FLUNG_TOKENIZER to the path of tokenizer.json."))))
             (session (load-tokenizer file) arguments)))))

(handler-case (main (uiop:command-line-arguments))
  (error (condition)
    (format *error-output* "flung-watch: ~A~%" (safe-text (princ-to-string condition)))
    (uiop:quit 1)))
