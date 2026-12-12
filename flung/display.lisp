(in-package #:flung-watch)

(defvar *display-painter* nil
  "The Clinedi painter for the current alternate screen.")

(defun safe-text (string)
  "Return STRING without terminal controls. Preserve line breaks."
  (clinedi:sanitize-text string))

(defun display-write (string)
  "Write the trusted STRING to standard output and flush the stream."
  (write-string string)
  (finish-output))

(defun call-with-display (thunk)
  "Run THUNK on the alternate screen and return the values of THUNK."
  (let ((*display-painter* (clinedi:make-frame-painter)))
    (unwind-protect
         (progn
           (display-write (clinedi:alternate-screen-enter-sequence))
           (funcall thunk))
      (display-write (format nil "~C[0m~C[?7h~C[?25h~C[?2026l~A"
                             #\Escape #\Escape #\Escape #\Escape
                             (clinedi:alternate-screen-leave-sequence))))))

(defun paint-rows (rows height width)
  "Paint ROWS on a screen of HEIGHT by WIDTH cells and return the painter."
  (clinedi:frame-painter-paint *display-painter* rows #'display-write
                               :height height :width width :cursor-visible-p nil))

(defun paint-status (string)
  "Show the setup message STRING and return the painter."
  (multiple-value-bind (height width) (clinedi:terminal-current-size :file-descriptor 1)
    (paint-rows (clinedi:wrap-text (safe-text string) width) height width)))

(defun token-strip (ids previous width)
  "Return rows of WIDTH marks for IDS and the number of changes since PREVIOUS."
  (let ((changed 0) (rows nil))
    (loop while ids
          do (push (with-output-to-string (out)
                     (loop repeat width while ids
                           for id = (pop ids)
                           for new = (not (eql id (pop previous)))
                           do (when new (incf changed))
                              (write-string
                               (clinedi:ansi-colorize
                                (cond ((= id 151645) "·") (new "█") (t "▪"))
                                (if new :yellow :green)) out)))
                   rows))
    (values (nreverse rows) changed)))

(defun reply-rows (tokenizer prefix guesses width)
  "Decode PREFIX and GUESSES together and return rows of WIDTH cells.
Highlight the current guesses from the first grapheme that differs."
  (let* ((text (safe-text (decode-tokens tokenizer (append prefix guesses))))
         (past (safe-text (decode-tokens tokenizer prefix)))
         (cut (or (mismatch past text) (length text)))
         (boundary (if (= cut (clinedi:grapheme-boundary-at-or-after text cut))
                       cut
                       (clinedi:grapheme-previous-boundary text cut)))
         (display (concatenate 'string (subseq text 0 boundary)
                               (clinedi:ansi-colorize (subseq text boundary) :cyan :bold t))))
    (mapcar #'second (clinedi:wrap-styled-text text display width))))

(defun step-title (width changes previous &key step steps block replay)
  "Return a title for BLOCK and STEP of STEPS that fits WIDTH cells.
Label CHANGES as new guesses if PREVIOUS is empty. Include the REPLAY state."
  (let* ((mode (case replay (:paused " Paused ") ((nil) " FLUNG ") (t " Replay ")))
         (label (if previous "changed" "new"))
         (title (format nil "~A  Step ~D/~D  Block ~D  ~D ~A"
                        (clinedi:ansi-reverse-video mode) step steps block changes label)))
    (if (<= (clinedi:ansi-display-width title) width)
        title
        (clinedi:text-cell-prefix
         (format nil "~D/~D  B~D  ~D ~A" step steps block changes label) width))))

(defun paint-step (tokenizer prefix ids previous &key step steps block replay final)
  "Show STEP of STEPS for BLOCK and return the painter.
Compare IDS to PREVIOUS. On the FINAL step, stop at the first end marker.
Use T for REPLAY during playback and :PAUSED during a pause."
  (multiple-value-bind (height width) (clinedi:terminal-current-size :file-descriptor 1)
    (multiple-value-bind (strip changes) (token-strip ids previous width)
      (let* ((title (step-title width changes previous :step step :steps steps
                                :block block :replay replay))
             (key (format nil "~A   ~A   · end   ~A"
                          (clinedi:ansi-colorize (if previous "█ changed" "█ new") :yellow)
                          (clinedi:ansi-colorize "▪ same" :green)
                          (clinedi:ansi-colorize "Current block" :cyan :bold t)))
             (hint (when (and replay (>= height 4))
                     (clinedi:text-cell-prefix
                      (format nil "Space ~A  ← → step  q finish"
                              (if (eq replay :paused) "resume" "pause")) width)))
             (available (if hint (1- height) height))
             (room (- available (length strip)))
             (header (append (when (> available 1) (list title))
                             (when (>= room 9) (list ""))
                             (when (>= room 2) strip)
                             (when (and (>= room 7) (<= (clinedi:ansi-display-width key) width))
                               (list key ""))))
             (guesses (if final
                          (subseq ids 0 (position 151645 ids))
                          (remove 151645 ids)))
             (rows (reply-rows tokenizer prefix guesses width))
             (frame (append header (last rows (- available (length header))))))
        (when hint
          (setf frame (append frame (make-list (- available (length frame)) :initial-element "")
                              (list hint))))
        (paint-rows frame height width)))))
