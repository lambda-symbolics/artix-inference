(in-package #:flung-watch)

(define-condition watch-error (error)
  ((message :initarg :message :reader watch-message))
  (:documentation "A problem with a request or the stream of guesses.")
  (:report (lambda (condition stream) (write-string (watch-message condition) stream))))

(defun fail (message)
  "Report MESSAGE and return to the prompt in interactive sessions."
  (error 'watch-error :message message))

(defstruct settings
  "Denoising parameters for the next prompt."
  (steps 32) (width 32) (budget 128) (seed 1973) (temperature "0.3"))

(defun request-line (tokenizer message settings)
  "Encode one independent turn in the dense decoder format."
  (let ((ids (encode-prompt tokenizer message))
        (budget (settings-budget settings))
        (width (settings-width settings)))
    (when (> (+ (length ids) budget) 16384)
      (fail "Use at most 16,384 tokens for the prompt and reply together."))
    (format nil "1 ~D ~D~@[ :~D~] ^~A ~{~D~^ ~}"
            budget (settings-seed settings) (unless (= width 128) width)
            (settings-temperature settings) ids)))

(defstruct frame
  "A single denoising step and the text committed in earlier blocks."
  prefix ids previous step block steps)

(defstruct recording
  "Every guess for one prompt and the final reply IDs."
  (frames (make-array 64 :adjustable t :fill-pointer 0)) reply)

(defun numbers (line)
  "Parse space-separated decimal fields without invoking the Lisp reader."
  (loop for word in (uiop:split-string line :separator '(#\Space))
        unless (zerop (length word)) collect
          (if (and (<= (length word) 6) (every #'digit-char-p word))
              (parse-integer word)
              (fail "Expected decimal fields from FLUNG."))))

(defun read-recording (stream settings &optional paint)
  "Return a recording of STREAM for SETTINGS. Call PAINT on each frame if given."
  (let* ((steps (settings-steps settings))
         (budget (settings-budget settings))
         (width (settings-width settings))
         (run (make-recording))
         (frames (recording-frames run))
         (prefix nil) (previous nil) (last-step 0) (offset 0) (unchanged 0) (done nil))
    (loop for line = (read-line stream nil) while line do
      (unless (uiop:string-prefix-p "step " line)
        (let* ((reply (numbers line))
               (end (position 151645 previous)))
          (unless (and done (or end (= (+ offset (length previous)) budget))
                       (equal reply (append prefix (subseq previous 0 end))))
            (fail "The final reply differs from the last guesses."))
          (setf (recording-reply run) reply)
          (return-from read-recording run)))
      (destructuring-bind (&optional pos step &rest ids) (numbers (subseq line 5))
        (unless step (fail "Missing step number."))
        (when (/= pos offset)
          (unless (and done (= pos (+ offset width)) (not (member 151645 previous)))
            (fail "Unexpected block offset."))
          (setf prefix (append prefix previous) previous nil last-step 0 offset pos done nil))
        (unless (and (not done) (= step (1+ last-step)) (< pos budget)
                     (= (length ids) (min width (- budget pos)))
                     (every (lambda (id) (< id 151936)) ids))
          (fail "Unexpected step or token count."))
        (setf unchanged (if (equal ids previous) (1+ unchanged) 0)
              done (or (= step steps) (= unchanged 4)))
        (let ((frame (make-frame :prefix prefix :ids ids :previous previous
                                 :step step :block (1+ (floor offset width)) :steps steps)))
          (vector-push-extend frame frames)
          (when done
            (loop for i from (- (length frames) step) below (length frames)
                  do (setf (frame-steps (aref frames i)) step)))
          (when paint (funcall paint frame)))
        (setf previous ids last-step step)))
    (fail "The recording ended before the final reply.")))

(defun show-frame (tokenizer frame &optional replay)
  "Draw FRAME at the current terminal size."
  (paint-step tokenizer (frame-prefix frame) (frame-ids frame) (frame-previous frame)
              :step (frame-step frame) :steps (frame-steps frame) :block (frame-block frame)
              :final (= (frame-step frame) (frame-steps frame)) :replay replay))

(defun run-live (tokenizer settings request)
  "Send REQUEST to the worker. Return the recording after the worker exits successfully."
  (let ((program (or (uiop:getenv "FLUNG_BACKEND") (fail "Set FLUNG_BACKEND to the worker path."))))
    (paint-status "Checking the GPU and loading FLUNG...")
    (let ((process (uiop:launch-program (list program (princ-to-string (settings-steps settings)))
                                        :input :stream :output :stream)))
      (unwind-protect
           (progn
             (with-open-stream (out (uiop:process-info-input process)) (write-line request out))
             (with-open-stream (in (uiop:process-info-output process))
               (flet ((paint (frame)
                        (show-frame tokenizer frame)
                        (sleep 0.045)))
                 (prog1 (read-recording in settings #'paint)
                   (paint-status "Waiting for the worker to finish...")
                   (when (read-line in nil) (fail "Unexpected data after the reply."))))))
        (unless (zerop (uiop:wait-process process))
          (fail "The worker was busy or failed. Check the service before retrying."))))))

(defun replay (terminal tokenizer run)
  "Play RUN from memory. Pause on Space and inspect adjacent guesses with the arrow keys."
  (let* ((frames (recording-frames run)) (last (1- (length frames)))
         (index 0) (paused nil))
    (unwind-protect
         (progn
           (clinedi:terminal-start terminal)
           (loop
             (show-frame tokenizer (aref frames index) (if paused :paused t))
             (let ((event (loop repeat (if paused 20 5)
                                when (clinedi:terminal-input-ready-p terminal)
                                  return (clinedi:terminal-read-event terminal)
                                do (sleep 0.01))))
               (cond ((or (member event '(:interrupt :escape :end-of-input :stream-end :submit))
                          (equal event '(:insert "q"))) (return))
                     ((equal event '(:insert " ")) (setf paused (not paused)))
                     ((eq event :left) (setf paused t index (max 0 (1- index))))
                     ((eq event :right) (setf paused t index (min last (1+ index))))
                     (paused)
                     ((= index last) (return))
                     (t (incf index))))))
      (clinedi:terminal-stop terminal))))

(defun read-message (terminal history)
  "Edit a message using the prompt history for this session."
  (clinedi:edit-line "flung> " :history history
                     :terminal-size-function #'clinedi:terminal-current-size
                     :raw-mode-function (lambda ()
                                          (clinedi:terminal-start terminal)
                                          (clinedi:terminal-interactive-p terminal))
                     :restore-function (lambda () (clinedi:terminal-stop terminal))
                     :keyboard-enhancement-p nil :bracketed-paste-p nil))

(defun show-settings (settings)
  "Print the parameters for the next live request."
  (format t "~D steps   ~D tokens per block   budget ~D   seed ~D   temperature ~A~%"
          (settings-steps settings) (settings-width settings) (settings-budget settings)
          (settings-seed settings) (settings-temperature settings)))

(defun temperature-p (value)
  "Check that VALUE is a decimal from 0.05 to 1."
  (let ((dot (position #\. value)))
    (and (<= (length value) 10)
         (<= (count #\. value) 1)
         (every (lambda (c) (find c "0123456789.")) value)
         (some #'digit-char-p value)
         (<= 1/20 (/ (parse-integer (remove #\. value))
                     (expt 10 (if dot (- (length value) 1 dot) 0))) 1))))

(defun change-setting (line settings)
  "Validate one slash command before updating SETTINGS."
  (let* ((parts (remove "" (uiop:split-string line) :test #'equal))
         (command (first parts)) (value (and (= 2 (length parts)) (second parts)))
         (n (and value (<= (length value) 10) (every #'digit-char-p value)
                 (parse-integer value))))
    (cond ((and (equal command "/steps") (member n '(16 32 64))) (setf (settings-steps settings) n))
          ((and (equal command "/block") (member n '(32 64 128))) (setf (settings-width settings) n))
          ((and (equal command "/budget") n (<= 1 n 512)) (setf (settings-budget settings) n))
          ((and (equal command "/seed") (typep n '(unsigned-byte 32))) (setf (settings-seed settings) n))
          ((and (equal command "/temperature") value (temperature-p value))
           (setf (settings-temperature settings) value))
          ((not (equal line "/settings")) (fail "Unknown command or invalid value. Try /help.")))
    (show-settings settings)))

(defun help ()
  "Print the available commands."
  (write-line "Enter a prompt for one live reply. Press Up to edit a previous prompt.
/demo             Watch a local recording
/replay           Replay the last live reply (Space to pause, arrows to step, q to finish)
/steps 16|32|64   Set the maximum steps per block
/block 32|64|128  Choose the number of tokens to denoise together
/budget 1..512    Limit the reply length in tokens
/seed N           Use an unsigned 32-bit seed
/temperature N    Set the denoising temperature from 0.05 to 1
/settings         Show the current values
/quit             Exit"))

(defun demo ()
  "Load a local recording made at 64 steps in 32-token blocks."
  (let ((file (uiop:getenv "FLUNG_DEMO")))
    (unless (and file (probe-file file)) (fail "Set FLUNG_DEMO to a local recording."))
    (with-open-file (in file)
      (read-recording in (make-settings :steps 64 :budget 256)))))

(defun session (tokenizer demo-only)
  "Run the prompt loop or show one local recording and exit."
  (let ((terminal (make-instance 'clinedi:posix-terminal :input-stream *standard-input*
                                 :output-stream *standard-output* :input-file-descriptor 0))
        (settings (make-settings)) (last nil) (history nil))
    (labels ((show (run)
               (format t "~&~A~%~%" (safe-text (decode-tokens tokenizer (recording-reply run)))))
             (play (run)
               (call-with-display (lambda () (replay terminal tokenizer run)))
               (show run))
             (ask (line)
               (let ((request (request-line tokenizer line settings)))
                 (setf history (append (last history 49) (list line))
                       last (call-with-display (lambda () (run-live tokenizer settings request))))
                 (show last))))
      (when demo-only (return-from session (play (demo))))
      (write-line "FLUNG   /demo  /replay  /help  /quit")
      (let ((notice (uiop:getenv "FLUNG_NOTICE")))
        (when notice (write-line (safe-text notice))))
      (show-settings settings)
      (loop
        (multiple-value-bind (input status) (read-message terminal history)
          (when (eq status :eof) (return))
          (let ((line (string-trim '(#\Space #\Tab #\Newline #\Return) (or input ""))))
            (unless (or (eq status :abort) (zerop (length line)))
              (handler-case
                  (cond ((equal line "/quit") (return))
                        ((equal line "/help") (help))
                        ((equal line "/demo") (play (demo)))
                        ((equal line "/replay") (if last (play last) (fail "Enter a live prompt first.")))
                        ((char= #\/ (char line 0)) (change-setting line settings))
                        (t (ask line)))
                (error (condition) (format t "~&~A~%" (safe-text (princ-to-string condition))))))))))))
