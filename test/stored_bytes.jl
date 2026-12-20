# A program's source holds `GlobalRef`s, and `summarysize` follows each into its
# `Core.Binding`. From Julia 1.12 a binding also lists the code that uses it
# (`backedges`), so the walk would go on into code compiled anywhere in the
# process: hundreds of MB that grow with every compilation (snag
# rkppl-three-test-a6c9f114). Global bindings are not the value's own storage,
# so the walk stops there; Base's default exclusions stay.
const BINDING_STORAGE_EXCLUDE = Union{DataType, Core.TypeName, Core.MethodInstance, Core.Binding}
stored_bytes(x) = Base.summarysize(x; exclude = BINDING_STORAGE_EXCLUDE)
