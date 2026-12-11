;;;; Run one answer per process inside the sandbox in check-qwen-swift.sh.
(in-package #:cl-user)

(defun check-sequence (function fixtures)
  "Check that FUNCTION returns the expected list without changing the input."
  (loop for (input expected) in fixtures
        for xs = (copy-tree input)
        for result = (funcall function xs)
        do (assert (equal xs input))
           (assert (equal result expected))
           (assert (not (loop for tail on xs thereis (eq tail (last result)))))
           (when result
             (assert (not (eq (last result) (last (funcall function xs))))))))

(defun check-cache (function)
  "Check that FUNCTION distinguishes a missing key from a cached NIL."
  (let ((table (make-hash-table :test 'equal)) (calls 0))
    (flet ((lookup (value)
             (multiple-value-list
              (funcall function table (list 'a)
                       (lambda () (incf calls) (values value :extra))))))
      (assert (equal (lookup nil) '(nil nil)))
      (assert (equal (lookup 23) '(nil t)))
      (assert (= calls 1))
      (clrhash table)
      (assert (equal (lookup 42) '(42 nil)))
      (assert (equal (lookup nil) '(42 t)))
      (assert (= calls 2))
      (assert (handler-case (progn (funcall function table :b (lambda () (error "miss"))) nil)
                (simple-error () t)))
      (assert (not (nth-value 1 (gethash :b table)))))))

(defun score-answer (name)
  "Test one DEFUN from standard input against the fixtures for NAME."
  (let* ((*read-eval* nil)
         (form (read))
         (eof (gensym)))
    (assert (eq eof (read *standard-input* nil eof)))
    (assert (and (eq 'defun (first form)) (eq name (second form))))
    (eval form)
    (let ((fn (symbol-function name)))
      (ecase name
        (cached (check-cache fn))
        (repeated
         (check-sequence fn '((nil nil) ((a b c) nil) ((nil a nil nil) (nil))
                              ((a b b c c a b) (a b c))
                              (((a) nil (b) nil (a) "x" "x") ((a) nil "x"))))
         (let ((xs (loop for i below 20000 collect i)))
           (assert (equal xs (funcall fn (append xs (reverse xs)))))))
        (runs
         (check-sequence fn '((nil nil) ((nil nil) ((nil . 2)))
                              ((nil 3 3 nil) ((nil . 1) (3 . 2) (nil . 1)))
                              (((a) (a) b (a)) (((a) . 2) (b . 1) ((a) . 1)))
                              (("a" "a" "b") (("a" . 2) ("b" . 1)))))
         (assert (equal (funcall fn (make-list 100000)) '((nil . 100000)))))))))

(score-answer (intern (second sb-ext:*posix-argv*)))
(write-line "passed")
