(kernel_item) @local.scope
(graph_item) @local.scope
(block) @local.scope

(generic_param name: (identifier) @local.definition)
(kernel_param name: (identifier) @local.definition)
(graph_param name: (identifier) @local.definition)
(let_statement name: (identifier) @local.definition)
(map_block var: (identifier) @local.definition)
(range_binding var: (identifier) @local.definition)
(for_statement var: (identifier) @local.definition)
(comptime_binding (identifier) @local.definition)

(identifier) @local.reference
