(defpackage #:flung-watch
  (:use #:cl)
  (:documentation "A terminal for watching FLUNG denoise a reply."))

(in-package #:flung-watch)

(defstruct tokenizer
  "The byte alphabet, merge rules and token spellings from a Qwen vocabulary."
  byte-ids merges spellings specials)

(defun byte-alphabet ()
  "Return the character for every byte in the GPT-2 alphabet."
  (let ((next 256))
    (coerce (loop for i below 256
                  collect (code-char (if (or (<= 33 i 126) (<= 161 i 172) (<= 174 i 255))
                                         i (prog1 next (incf next)))))
            'string)))

(defun merge-key (left right)
  "Pack two 18-bit token IDs into one integer."
  (logior (ash left 18) right))

(defun load-tokenizer (pathname)
  "Read the Qwen vocabulary and merge rules from PATHNAME and return a tokenizer."
  (let* ((data (with-open-file (input pathname :external-format :utf-8)
                 (yason:parse input :json-arrays-as-vectors nil)))
         (model (gethash "model" data))
         (vocab (gethash "vocab" model))
         (added (gethash "added_tokens" data))
         (alphabet (byte-alphabet))
         (byte-ids (map 'vector (lambda (c) (gethash (string c) vocab)) alphabet))
         (bytes (make-array (1+ (reduce #'max alphabet :key #'char-code))
                            :element-type '(unsigned-byte 8)))
         (spellings (make-array (+ (hash-table-count vocab) (length added))))
         (merges (make-hash-table :size (hash-table-count vocab))))
    (loop for c across alphabet for i from 0 do (setf (aref bytes (char-code c)) i))
    (loop for word being the hash-keys of vocab using (hash-value id)
          do (setf (aref spellings id)
                   (map '(vector (unsigned-byte 8)) (lambda (c) (aref bytes (char-code c))) word)))
    ;; Qwen numbers merged tokens in the order of the rules.
    (loop for rule in (gethash "merges" model) for id from 256
          for split = (position #\Space rule)
          for left = (subseq rule 0 split) for right = (subseq rule (1+ split))
          do (assert (eql id (gethash (concatenate 'string left right) vocab)))
             (setf (gethash (merge-key (gethash left vocab) (gethash right vocab)) merges) id))
    (make-tokenizer
     :byte-ids byte-ids :merges merges :spellings spellings
     :specials (loop for token in added for id = (gethash "id" token)
                     for text = (gethash "content" token)
                     do (setf (aref spellings id) (sb-ext:string-to-octets text :external-format :utf-8))
                     collect (cons text id)))))

(defun decode-tokens (tokenizer ids)
  "Return the text of IDS, including special tokens. Use U+FFFD for missing or invalid bytes."
  (let ((bytes (make-array 256 :element-type '(unsigned-byte 8) :adjustable t :fill-pointer 0))
        (spellings (tokenizer-spellings tokenizer)))
    (dolist (id ids)
      (loop for byte across (if (and (integerp id) (<= 0 id) (< id (length spellings)))
                                (aref spellings id) #(239 191 189))
            do (vector-push-extend byte bytes)))
    (sb-ext:octets-to-string bytes :external-format '(:utf-8 :replacement #\Replacement_Character))))

(defun merge-tokens (tokenizer text start end)
  "Return the IDs after byte pair encoding of TEXT from START up to END."
  (let* ((bytes (sb-ext:string-to-octets text :start start :end end :external-format :utf-8))
         (ids (loop for byte across bytes collect (aref (tokenizer-byte-ids tokenizer) byte)))
         (rules (tokenizer-merges tokenizer)))
    (loop
      (let ((best nil) (key nil))
        (loop for (left right) on ids while right
              for pair = (merge-key left right) for id = (gethash pair rules)
              when (and id (or (null best) (< id best))) do (setf best id key pair))
        (unless best (return ids))
        (loop for tail on ids while (cdr tail)
              when (= key (merge-key (first tail) (second tail)))
                do (setf (car tail) best (cdr tail) (cddr tail)))))))

(defun character-kind (c)
  "Return the character class of C in the Qwen split pattern."
  (cond ((member c '(#\Return #\Newline)) :newline)
        ((sb-unicode:whitespace-p c) :space)
        (t (case (sb-unicode:general-category c)
             ((:lu :ll :lt :lm :lo) :letter)
             ((:nd :nl :no) :number)
             (otherwise :symbol)))))

(defun piece-end (text start end)
  "Return the end of the first Qwen split pattern match in TEXT between START and END."
  (labels ((kind (i) (and (< i end) (character-kind (char text i))))
           (skip (i class) (loop while (eq (kind i) class) do (incf i) finally (return i))))
    (let ((c (char text start)) (next (1+ start)))
      (when (char= c #\')
        (dolist (suffix '("s" "t" "re" "ve" "m" "ll" "d"))
          (let ((stop (+ next (length suffix))))
            (when (and (<= stop end) (string-equal suffix text :start2 next :end2 stop))
              (return-from piece-end stop)))))
      (cond ((eq (kind start) :number) next)
            ((eq (kind start) :letter) (skip next :letter))
            ((and (not (eq (kind start) :newline)) (eq (kind next) :letter)) (skip next :letter))
            ((or (eq (kind start) :symbol) (and (char= c #\Space) (eq (kind next) :symbol)))
             (skip (skip next :symbol) :newline))
            (t
             ;; Keep whitespace through the last newline. Otherwise reserve one
             ;; space before the next word or punctuation mark.
             (loop with line-end = nil for i from start for class = (kind i)
                   while (member class '(:space :newline))
                   when (eq class :newline) do (setf line-end (1+ i))
                   finally (return (or line-end (if (= i end) i (max next (1- i)))))))))))

(define-condition chat-marker-in-prompt (error) ()
  (:documentation "The prompt contains a marker for the start or end of a turn.")
  (:report "Remove chat markers from the prompt."))

(defun encode-prompt (tokenizer message)
  "Return the token IDs for a single user MESSAGE and the start of the assistant turn."
  (dolist (marker '("<|im_start|>" "<|im_end|>" "<|endoftext|>"))
    (when (search marker message) (error 'chat-marker-in-prompt)))
  (let ((text (sb-unicode:normalize-string
               (format nil "<|im_start|>user~%~A<|im_end|>~%<|im_start|>assistant~%" message) :nfc))
        (start 0) (ids nil))
    (flet ((encode-until (end)
             (loop while (< start end) for stop = (piece-end text start end)
                   do (dolist (id (merge-tokens tokenizer text start stop)) (push id ids))
                      (setf start stop))))
      (loop for i below (length text) when (char= (char text i) #\<) do
        (loop for (name . id) in (tokenizer-specials tokenizer) for end = (+ i (length name))
              when (and (<= end (length text)) (string= name text :start2 i :end2 end))
                do (encode-until i) (push id ids) (setf start end) (return)))
      (encode-until (length text)))
    (nreverse ids)))
