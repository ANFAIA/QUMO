"""QUMO fault-tolerant programming layer (native re-implementation of Guppy FT ideas).

    qumo.ft.pauli      symplectic Pauli operators, stabilizer groups with phases
    qumo.ft.code       StabilizerCode + library (Steane, Iceberg, [[4,2,2]], [[5,1,3]], surface/repetition adapters)
    qumo.ft.verify     valid_clifford_implementation / valid_stabilizer_state_preparation (tableau)
    qumo.ft.faults     fault_tolerant_state_preparation: exact t-fault-tolerance check (arXiv:2611.25107, Def. 1)
    qumo.ft.gadgets    physical primitives of the Steane and Iceberg architectures (+ magic-state check)
    qumo.ft.magic_faults  magic_state_sign_faults: exact sign-fault (T-input noise) enumeration of magic-state preparations (arXiv:2612.10263)
    qumo.ft.arch       Architecture, QECPolicy, FactoryConf, SteaneBuilder, IcebergBuilder
    qumo.ft.logical    LogicalProgram: the logical-level IR and API
    qumo.ft.classical  classical expressions (deferred reads, Pauli frame, classical lane)
    qumo.ft.encode     compile / encode / check_may_encode
    qumo.ft.implement  implement_ops: allocator, factories, QEC policy, frame, decoding
    qumo.ft.rz         Clifford+T Rz synthesis and the comparator RUS Rz (run-time angles)
    qumo.ft.emulate    emulation with noise, logical semantics, error-rate sweeps
    qumo.ai.ft_tools   JSON + MCP tools (qumo_ft_codes, qumo_ft_encode, qumo_ft_verify);
                       in `qumo/ai`, so that `qumo.ft` does not import `qumo.ai`

See docs/reference/ft.md. Guppy FT: https://github.com/Quantinuum/guppyft (Apache-2.0).
"""
