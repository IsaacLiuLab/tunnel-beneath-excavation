# Finite element results of the model boxes ("Model tests with alpha = 1", Fig. 8)

Prototype scale; kN, m, kPa; displacements in m. Code: `fe/box/` (see its README). Case definitions: `fe/box/box_cases.py`.

## Free field of the boxes (computed for this repository)
`free_field_<case>.json`, written by `fe/box/box_free_field.py` (box without the tunnel). The archived runs kept only the
results of the ring relations, not the boundary samples, so the free-field analyses (9-20 s each, 380 s for Mao) were
repeated with the same mesh settings; the element counts are those of the archived runs and the samples reproduce the
archived normal stress and radial displacement on the boundary to 2e-10 kPa and 2e-14 m.

| File | Box | Sections x0 (m) | Used for |
|---|---|---|---|
| `free_field_li_He4_slip_exc.json`, `..._He8_...`, `..._He12_...` | Li et al. (2025), soil removed, Es 10 MPa | 0 | a0, a2 of "Model tests with alpha = 1", Table 2 Case 9, Fig. 8(a) |
| `free_field_li_He12_slip_wide.json` | same pit in a 160 x 140 x 90 m rigid-base domain, force sheet | 0 | large-domain check (-123.6 kPa) |
| `free_field_cheng38_slip_exc.json` | Cheng et al. (2021), soil removed, right tunnel e = +6.5 m | 0 | "Model tests with alpha = 1", Table 2 Case 10, Fig. 8(b), (c) |
| `free_field_mao_slip_exc.json` | Mao et al. (2026), soil removed, Es 93 MPa | 0, 1, ..., 20 | Table 2 Case 8, Fig. 8(d), (e) |

Keys: `ring[x0]` = syy, szz, tyz (tension positive), ux, uy, uz (z positive downward) at the angles `theta_deg` from the
crown toward +y; `axis` = x (m, x >= 0), up and lateral (ring-mean displacement, m, upward and +y), q_l (D sigma_z at the
axis, kN/m, relief positive); `case` = the box case; `solver` = conjugate-gradient iterations and relative residual.

## Box with the tunnel (archived results, copied unchanged)
These files are the results of the archived analysis (gmsh mesh, PyAMG solver; produced by the code now in `fe/box/box_fe.py`). Layout: `case` (input) and `fe`
(results: `harm` a0-a4 of the change in earth pressure at x = 0, `contact` theta and dp at x = 0, `crown_dp` along the crown,
`crown` and `invert` vertical displacements, `dDv`, `hoop`, `equilibrium`, `solver`, `seconds`).

| File | SHA-256 | Used for |
|---|---|---|
| `li_He4_slip_exc.json` | 747eecafabcd9566e9d2d300061f7cefc77484551aa405816abfcd934adda571 | FE a0 within 1.5 kPa; a1 range |
| `li_He8_slip_exc.json` | 3957df6fcca480b529f418c7c909c166d1665013fc0cd17510537082751ffed6 | as above |
| `li_He12_slip_exc.json` | 971d3a01808b4119a80397a9d5afcbbce05766627d02e250eade9f6c2da389fd | as above; Fig. 8(a) dotted line; a1 = +3.6 kPa |
| `cheng38_slip_exc.json` | 724d9ce48b4934e702af30d2a9766f0beaf6e51a5e0df03ec88762ce674a229a | Fig. 8(b), (c) dotted lines; a1 = -39.2 kPa |
| `mao_slip_exc.json` | ef6e1fbb8ff9ad4d56aa612aec9565338c101dc1212f02d4879d044b77816d70 | Fig. 8(d)-(f) dotted lines; crown -81 kPa; a1 |
| `li_He12_slip.json` | 70f0728bf6fd4a700e3ea67d1e1e2e6a35b5a9e528d2ffc55f8fdbd7aafbddc9 | force sheet, Es 10 MPa: reference of the modulus factors |
| `li_He12_slip_E5.json` | 630b846901745a71ed4f84411ded0b3b3e9543475d132ff575975afe1a2f34f7 | force sheet, Es 5 MPa: factor 1.22 |
| `li_He12_slip_E20.json` | 1e611219fe3a20f9f0db9d6c8809e144654b3cc6fd8b547ebf5a83de594ebf1e | force sheet, Es 20 MPa: factor 0.74 |

The same results with the tunnel were reused unchanged by the later rerun of the model-box calculations (the
`fe` entries of the three baseline files of that rerun are identical to the files above). The Li and Mao models are quarter models with the tunnel on the plane y = 0: `contact`
covers 0-180 deg and is mirrored for the full ring. The Cheng model has the tunnel at y = 6.5 m and covers the full ring.
