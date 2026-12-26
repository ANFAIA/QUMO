"""QUMO quantum error correction + experimentalist toolkit.

    qumo.qec.codes            repetition / rotated surface code memory circuits, to_stim()
    qumo.qec.dem              detector error model extraction (Stim-exact, with decomposition)
    qumo.qec.dem_compare      gather_dem, compare_dem: exact DEM comparison by symptom class (DEMVal oracle)
    qumo.qec.distance         circuit_distance, verify_witness: exact circuit distance of a DEM (hyperedges kept);
                              circuit_distance_reduced: row-projection lower bound + lifted witness (d >= 7)
    qumo.qec.decoders         MatchingGraph, UnionFindDecoder, MwpmDecoder, LookupTableDecoder
    qumo.qec.gap              GapDecoder, gap_dem, postselection_curve: complementary-gap soft output of matching
    qumo.qec.gap_calibration  fit_gap_slope, residual_risk, gate_threshold, deferred_fraction_limit, residual_limit: gap calibration (arXiv:2612.20553)
    qumo.qec.experiments      Sinter-style memory experiments and threshold sweeps

The noise model, RB and readout mitigation live in qumo.noise. Simulation back-ends live in qumo.sim.stabilizer (tableau) and qumo.sim.frame
(bit-packed Pauli frames). See docs/reference/qec.md.
"""
