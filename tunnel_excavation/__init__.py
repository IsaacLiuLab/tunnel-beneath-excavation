"""Analytical solution for the response of a shield tunnel to an overlying excavation.

Modules
  free_field    Mindlin free field of the excavation, wall friction, free-field heave above a stiff stratum
  ring          Fourier-order soil-lining interaction (full slip, no slip, finite interface stiffness psi)
  bedded_ring   bedded ring model (radial springs on fixed ground) used for comparison
  moment_ratio  closed-form moment ratio Q_F of the present solution and a ring on springs
  beam          Pasternak beam for tunnel heave (force and displacement input) and the n = 1 order
  measured_responses  harmonic coefficients of measured data and the unloading coefficient alpha derived from measured responses
  thick_ring    plane-strain thick lining in elastic ground (Appendix B)
  model_box     free field sampled from finite element runs of a model box (Cases 8-10) and its n = 1 beam
  centrifuge_records  response groups of the centrifuge records of Zheng et al. (2010) and Ng et al. (2015)
  io            paths, case files, measured data and result files of this repository
  plotting      common figure style and ring diagrams
"""
__version__ = "1.0.0"
