;; Replace the example address with the WireGuard address of the inference host.
;; The local router does not check this value. Use a dedicated variable so the
;; client never sends credentials for another provider to the local endpoint.
(platform-set-environment-variable *platform* "ARTIX_LOCAL_BEARER" "unused-local-value")
(register-openai-compatible-provider
 :name "artix"
 :description "Qwen4, Inkling and Majorana on Artix"
 :endpoint "http://192.0.2.1:8080/v1/chat/completions"
 :api-key-environment-variable "ARTIX_LOCAL_BEARER"
 :reasoning-parameter "reasoning_effort"
 :models '((:name "qwen4-35b-a3b" :context-window 176128)
            (:name "inkling-2-mini" :context-window 176128)
            (:name "majorana-1" :context-window 176128)))
