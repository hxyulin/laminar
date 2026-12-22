; Automatically highlight inline CUDA/Metal/GLSL/C++ inside `intrinsic` and `prelude` blocks.

(intrinsic_block
  backend: (backend_name) @_lang
  (#eq? @_lang "cuda")
  code: (raw_string_literal) @injection.content
  (#set! injection.language "cuda"))

(intrinsic_block
  backend: (backend_name) @_lang
  (#eq? @_lang "metal")
  code: (raw_string_literal) @injection.content
  (#set! injection.language "cpp"))

(intrinsic_block
  backend: (backend_name) @_lang
  (#eq? @_lang "vulkan")
  code: (raw_string_literal) @injection.content
  (#set! injection.language "glsl"))

(intrinsic_block
  backend: (backend_name) @_lang
  (#eq? @_lang "cpu")
  code: (raw_string_literal) @injection.content
  (#set! injection.language "cpp"))

(prelude_item
  backend: (backend_name) @_lang
  (#eq? @_lang "cuda")
  code: (raw_string_literal) @injection.content
  (#set! injection.language "cuda"))

(prelude_item
  backend: (backend_name) @_lang
  (#eq? @_lang "metal")
  code: (raw_string_literal) @injection.content
  (#set! injection.language "cpp"))

(prelude_item
  backend: (backend_name) @_lang
  (#eq? @_lang "vulkan")
  code: (raw_string_literal) @injection.content
  (#set! injection.language "glsl"))
