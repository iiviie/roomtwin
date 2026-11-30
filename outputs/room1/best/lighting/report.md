# Lighting estimate — auto report

method dir: `outputs/room1/best`; generated 2026-11-30T20:03:40

## Exposures

| image | session | t | N | ISO | Bv (Apple) | Bv from exposure | AWB K |
|---|---|---|---|---|---|---|---|
| IMG_7280 | A | 1/50 | 1.6 | 400 | +0.56 | +0.09 | 4899.0 |
| IMG_7281 | A | 1/50 | 2.2 | 640 | +1.10 | +0.33 | 4958.0 |
| IMG_7282 | A | 1/33 | 1.6 | 640 | -0.75 | -1.18 | 4994.0 |
| IMG_7283 | A | 1/33 | 1.6 | 400 | +0.17 | -0.51 | 5021.0 |
| IMG_7284 | A | 1/50 | 1.6 | 400 | +0.64 | +0.09 | 4945.0 |
| IMG_7285 | A | 1/50 | 1.6 | 400 | +0.63 | +0.09 | 4887.0 |
| IMG_7287 | B | 1/50 | 1.6 | 160 | +1.55 | +1.42 | 4423.0 |
| IMG_7288 | B | 1/50 | 1.6 | 200 | +1.55 | +1.09 | 4423.0 |
| IMG_7289 | B | 1/50 | 1.6 | 320 | +1.03 | +0.41 | 4471.0 |
| IMG_7290 | B | 1/50 | 1.6 | 125 | +2.22 | +1.77 | 3400.0 |
| IMG_7291 | B | 1/50 | 1.6 | 320 | +0.55 | +0.41 | 4364.0 |
| IMG_7292 | B | 1/50 | 1.6 | 250 | +1.16 | +0.77 | 5079.0 |
| IMG_7293 | B | 1/33 | 1.6 | 400 | +0.01 | -0.51 | 5067.0 |

## Calibration check (same wall cell in different photos)

```
{
 "exif": {
  "within_session": {
   "n_cell_obs": 1577,
   "median_abs_dev_ev": 0.09667372658950146,
   "p90_abs_dev_ev": 0.26017479745179123,
   "median_abs_dev_pct": 6.930523128423927
  },
  "per_view_offset_ev": {
   "IMG_7280": {
    "median_dev_ev": 0.0019465212869200776,
    "n_cells": 346
   },
   "IMG_7285": {
    "median_dev_ev": -0.09990370701770379,
    "n_cells": 337
   },
   "IMG_7289": {
    "median_dev_ev": -0.25533500528365716,
    "n_cells": 49
   },
   "IMG_7291": {
    "median_dev_ev": -0.08642159932898852,
    "n_cells": 76
   },
   "IMG_7281": {
    "median_dev_ev": 0.09520101849798124,
    "n_cells": 414
   },
   "IMG_7288": {
    "median_dev_ev": -0.07996231132837339,
    "n_cells": 71
   },
   "IMG_7287": {
    "median_dev_ev": 0.25979523603866084,
    "n_cells": 70
   },
   "IMG_7290": {
    "median_dev_ev": 0.1774779607852297,
    "n_cells": 35
   },
   "IMG_7292": {
    "median_dev_ev": -0.1158418351084538,
    "n_cells": 24
   },
   "IMG_7284": {
    "median_dev_ev": 0.04040206950249825,
    "n_cells": 150
   },
   "IMG_7283": {
    "median_dev_ev": -0.21196785320838263,
    "n_cells": 5
   }
  },
  "across_sessions_B_minus_A_ev": {
   "n_cells": 547,
   "median": 0.37385528795279743,
   "p10": 0.07543450895817962,
   "p90": 0.5265530475598706
  }
 },
 "bv": {
  "within_session": {
   "n_cell_obs": 1577,
   "median_abs_dev_ev": 0.18315716851662334,
   "p90_abs_dev_ev": 0.40358909569298085,
   "median_abs_dev_pct": 13.536578319531788
  },
  "per_view_offset_ev": {
   "IMG_7280": {
    "median_dev_ev": -0.15742033519908616,
    "n_cells": 346
   },
   "IMG_7285": {
    "median_dev_ev": -0.1204356210523776,
    "n_cells": 337
   },
   "IMG_7289": {
    "median_dev_ev": -0.11302489554507256,
    "n_cells": 49
   },
   "IMG_7291": {
    "median_dev_ev": -0.13057579566240896,
    "n_cells": 76
   },
   "IMG_7281": {
    "median_dev_ev": 0.312987886564579,
    "n_cells": 414
   },
   "IMG_7288": {
    "median_dev_ev": 0.08577228225169131,
    "n_cells": 71
   },
   "IMG_7287": {
    "median_dev_ev": 0.0809182246847624,
    "n_cells": 70
   },
   "IMG_7290": {
    "median_dev_ev": 0.48492601527108103,
    "n_cells": 35
   },
   "IMG_7292": {
    "median_dev_ev": -0.4656411766659816,
    "n_cells": 24
   },
   "IMG_7284": {
    "median_dev_ev": -0.2913430765785898,
    "n_cells": 150
   },
   "IMG_7283": {
    "median_dev_ev": -0.11506469398736963,
    "n_cells": 5
   }
  },
  "across_sessions_B_minus_A_ev": {
   "n_cells": 547,
   "median": 0.3908441907264093,
   "p10": 0.1712859534451745,
   "p90": 0.5447145209475746
  }
 }
}
```

## Fits

```
{
 "A": {
  "session": "A",
  "views": [
   "IMG_7280",
   "IMG_7281",
   "IMG_7282",
   "IMG_7283",
   "IMG_7284",
   "IMG_7285"
  ],
  "calibration": "exif",
  "n_samples": 40458,
  "lamp_axis": [
   0.0,
   -1.0,
   0.0
  ],
  "lamp_axis_tilt_deg": 0.0,
  "coef_L": {
   "tube_light": 0.0,
   "desk_lamp": 1.497756390541363,
   "fairy_lights": 0.0,
   "window": 5.004222934706609,
   "ambient": 9.881746783697047,
   "lamp_bounce": 0.3878235734407828,
   "tube_light_iso": 34.577805202369554
  },
  "I0_cd": {
   "tube_light": 0.0,
   "desk_lamp": 6.273787297855882,
   "fairy_lights": 0.0,
   "lamp_bounce": 1.6245115856140064,
   "tube_light_iso": 144.8391717346975
  },
  "flux_lm": {
   "tube_light": 910.048690141003,
   "tube_light_sin_part": 0.0,
   "tube_light_iso_part": 910.048690141003,
   "desk_lamp": 19.709684085129,
   "fairy_lights": 0.0
  },
  "window_L_fit_cd_m2": 20.961640011466454,
  "gather_scale": null,
  "window_L_measured_cd_m2": 1.4476078748703003,
  "model": "const",
  "rho_wall_used": 0.75,
  "E_ambient_lux": 41.392564133729614,
  "E_ambient_note": "fitted constant indirect irradiance",
  "lamp_bounce": {
   "I0_cd": 1.6245115856140064,
   "flux_lm": 5.103553663036469,
   "flux_ratio_to_lamp": 0.25893635032370266,
   "note": "upward Lambertian disk on the desk under the lamp = lamp light bounced off the white base/tray/desk"
  },
  "fit": {
   "rms_log2": 0.18445756104320638,
   "mad_log2": 0.16772038052424118,
   "bias_log2": 0.028502895546129184,
   "inlier_frac": 0.6648376093726828,
   "n": 40458,
   "r2_lin": 0.5463857282147764
  },
  "loo": {
   "IMG_7280": {
    "rms_log2": 0.16475664498813317,
    "bias_log2": -0.02723520393262033,
    "rms_log2_const_baseline": 0.17025801539421082,
    "corr_log": 0.30436429876934046,
    "n": 6000,
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.4693826814261015,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 9.536780526484181,
     "lamp_bounce": 0.5036164855581347,
     "tube_light_iso": 23.997280732008633
    }
   },
   "IMG_7281": {
    "rms_log2": 0.259050005248736,
    "bias_log2": -0.11105971256633787,
    "rms_log2_const_baseline": 0.2545500695705414,
    "corr_log": 0.4157831314856576,
    "n": 6000,
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.4376407123634127,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 9.370262268306451,
     "lamp_bounce": 0.5856315680097752,
     "tube_light_iso": 42.426484166066864
    }
   },
   "IMG_7282": {
    "rms_log2": 0.767568873429575,
    "bias_log2": 0.7732689703990492,
    "rms_log2_const_baseline": 0.6489676237106323,
    "corr_log": 0.7271339362872901,
    "n": 6000,
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.5429587080754554,
     "fairy_lights": 0.0,
     "window": 7.250094180186996,
     "ambient": 9.831731904219847,
     "lamp_bounce": 0.3400152800971768,
     "tube_light_iso": 35.27065232545318
    }
   },
   "IMG_7283": {
    "rms_log2": 0.20643536903530688,
    "bias_log2": -0.20536330798341504,
    "rms_log2_const_baseline": 0.2795007526874542,
    "corr_log": 0.6851910092037282,
    "n": 6000,
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.2300333567600106,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 9.196389102181014,
     "lamp_bounce": 0.9838191232486944,
     "tube_light_iso": 18.51238968543783
    }
   },
   "IMG_7284": {
    "rms_log2": 0.3932133523511188,
    "bias_log2": -0.3655265749242648,
    "rms_log2_const_baseline": 0.5395565032958984,
    "corr_log": 0.8582793288910094,
    "n": 6000,
    "coef": {
     "tube_light": 37.76256215397897,
     "desk_lamp": 1.4090308475261093,
     "fairy_lights": 0.0,
     "window": 0.3901761677984459,
     "ambient": 9.559894657496313,
     "lamp_bounce": 0.5882429993247442,
     "tube_light_iso": 0.0
    }
   },
   "IMG_7285": {
    "rms_log2": 0.2408505990954546,
    "bias_log2": 0.14917560361410873,
    "rms_log2_const_baseline": 0.24838785827159882,
    "corr_log": 0.2970948445179527,
    "n": 6000,
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.330627314581476,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 10.010012986183881,
     "lamp_bounce": 0.6920062854636758,
     "tube_light_iso": 34.34280543398014
    }
   }
  },
  "alternatives": {
   "lamp_axis_free_sphere": {
    "axis": [
     0.0,
     -1.0,
     0.0
    ],
    "tilt_deg": 0.0,
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.497756390541363,
     "fairy_lights": 0.0,
     "window": 5.004222934706609,
     "ambient": 9.881746783697047,
     "lamp_bounce": 0.3878235734407828,
     "tube_light_iso": 34.577805202369554
    },
    "fit": {
     "rms_log2": 0.18445756104320638,
     "mad_log2": 0.16772038052424118,
     "bias_log2": 0.028502895546129184,
     "inlier_frac": 0.6648376093726828,
     "n": 40458,
     "r2_lin": 0.5463857282147764
    }
   },
   "lamp_lobe_cos^0.5": {
    "axis": [
     0.0,
     -1.0,
     0.0
    ],
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 0.9968024883624306,
     "fairy_lights": 0.0,
     "window": 5.15108098133357,
     "ambient": 9.87132915842754,
     "lamp_bounce": 0.3895579602993135,
     "tube_light_iso": 34.631742093914646
    },
    "fit": {
     "rms_log2": 0.18447144046383784,
     "mad_log2": 0.16793638822258689,
     "bias_log2": 0.02824364781865012,
     "inlier_frac": 0.6646893074299274,
     "n": 40458,
     "r2_lin": 0.5466461725781759
    }
   },
   "with_fairy_term": {
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.4808422130217556,
     "fairy_lights": 11.917663282952546,
     "window": 0.0,
     "ambient": 9.925709434544993,
     "lamp_bounce": 0.41725440566791344,
     "tube_light_iso": 27.84263686578036
    },
    "fit": {
     "rms_log2": 0.19141036440061754,
     "mad_log2": 0.17896468619770725,
     "bias_log2": 0.035602485885940074,
     "inlier_frac": 0.675391764298779,
     "n": 40458,
     "r2_lin": 0.4951437952689123
    },
    "fairy_flux_lm_if_isotropic": 627.3206506033573
   },
   "without_window_term": {
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.495130441024542,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 9.913913239308764,
     "lamp_bounce": 0.38560401211730644,
     "tube_light_iso": 35.18220938600572
    },
    "fit": {
     "rms_log2": 0.18305173355286355,
     "mad_log2": 0.16524077187390468,
     "bias_log2": 0.028737232891519304,
     "inlier_frac": 0.6623906273172179,
     "n": 40458,
     "r2_lin": 0.5530331778726922
    }
   },
   "lamp_isotropic": {
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 0.35600383000324093,
     "fairy_lights": 0.0,
     "window": 3.991893375629912,
     "ambient": 9.883047652103105,
     "lamp_bounce": 0.9939679974775567,
     "tube_light_iso": 33.612910800012685
    },
    "fit": {
     "rms_log2": 0.19526963048551213,
     "mad_log2": 0.17762818731837385,
     "bias_log2": 0.02578813689598664,
     "inlier_frac": 0.672623461367344,
     "n": 40458,
     "r2_lin": 0.49992759987780844
    }
   },
   "without_lamp_bounce": {
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.8632415337807506,
     "fairy_lights": 0.0,
     "window": 4.81363901153157,
     "ambient": 9.898027968383234,
     "lamp_bounce": 0.0,
     "tube_light_iso": 34.65997635132631
    },
    "fit": {
     "rms_log2": 0.1812481727473866,
     "mad_log2": 0.16481604744066208,
     "bias_log2": 0.02830050094466697,
     "inlier_frac": 0.6608334569182857,
     "n": 40458,
     "r2_lin": 0.5595747381774399
    }
   },
   "tube_sin_lobe_only": {
    "coef": {
     "tube_light": 28.294134008208985,
     "desk_lamp": 1.496087115513457,
     "fairy_lights": 0.0,
     "window": 4.7929231037474285,
     "ambient": 10.123138410285504,
     "lamp_bounce": 0.35237669672289396,
     "tube_light_iso": 0.0
    },
    "fit": {
     "rms_log2": 0.13642504723314602,
     "mad_log2": 0.11958255993909407,
     "bias_log2": 0.018156319200406824,
     "inlier_frac": 0.5579366256364625,
     "n": 40458,
     "r2_lin": 0.4567627962319364
    }
   },
   "ambient_only_baseline": {
    "coef": 10.805439834445552,
    "fit": {
     "rms_log2": 0.31956298934478344,
     "mad_log2": 0.2999712764642536,
     "bias_log2": -0.016909330483312238,
     "inlier_frac": 0.8145237035938504,
     "n": 40458,
     "r2_lin": -0.008784537272219728
    }
   }
  },
  "photometric_vs_model_by_plane_heldout": {
   "0": {
    "n": 3057,
    "E_photometric_median_lux": 69.79238891601562,
    "ratio_model_over_photometric_median": 0.7444584919170052,
    "ratio_p25": 0.7125513174081216,
    "ratio_p75": 0.7892738265127929
   },
   "2": {
    "n": 11973,
    "E_photometric_median_lux": 33.6573600769043,
    "ratio_model_over_photometric_median": 1.4558927869330036,
    "ratio_p25": 0.8673131304088431,
    "ratio_p75": 1.7097215892161042
   },
   "3": {
    "n": 16053,
    "E_photometric_median_lux": 43.04364013671875,
    "ratio_model_over_photometric_median": 0.9929249535466864,
    "ratio_p25": 0.8773588886402333,
    "ratio_p75": 1.1327378764047624
   },
   "4": {
    "n": 1364,
    "E_photometric_median_lux": 45.93435287475586,
    "ratio_model_over_photometric_median": 0.8846913590268309,
    "ratio_p25": 0.828071143277111,
    "ratio_p75": 1.0537579284462963
   },
   "6": {
    "n": 3553,
    "E_photometric_median_lux": 48.240848541259766,
    "ratio_model_over_photometric_median": 0.9560241154643137,
    "ratio_p25": 0.8250746154051445,
    "ratio_p75": 1.1625555278049498
   }
  },
  "desk_albedo_ratio_to_wall": 1.0,
  "n_samples_by_class": {
   "wall_ceiling": 36000,
   "desk_top": 0,
   "clipped_censored": 4458
  },
  "fit_by_class": {
   "wall_ceiling": {
    "rms_log2": 0.18445756104320638
   },
   "desk_top": {
    "rms_log2": null
   }
  },
  "mean_contribution_on_fit_surfaces_cd_m2": {
   "tube_light": 0.0,
   "desk_lamp": 0.0033550434941303736,
   "fairy_lights": 0.0,
   "window": 0.05096425320391557,
   "ambient": 9.881746783700857,
   "lamp_bounce": 0.016510083773597743,
   "tube_light_iso": 1.634839663385627
  },
  "source_xyz_coef": {
   "tube_light": [
    30.643165956088072,
    27.486333794721784,
    28.19834449834922
   ],
   "desk_lamp": [
    0.0,
    0.0,
    0.0
   ],
   "ambient": [
    10.311484456732295,
    10.223858948765237,
    6.224441999119975
   ]
  },
  "lobe_flux_lm_per_cd": {
   "tube_light": 4.934788601112871,
   "tube_light_iso": 6.2831669032735356,
   "desk_lamp": 3.141592653589793,
   "fairy_lights": 12.566370614359172
  },
  "clip_check": {
   "n": 2569,
   "required_lamp_scale_median": 1.1356052881090424,
   "p25": 0.7774875975294412,
   "p75": 2.716947761235457,
   "frac_already_consistent": 0.4367458154924095,
   "note": "factor the fitted lamp terms must be multiplied by so clipped wall pixels near the lamp reach saturation (lower bound)"
  }
 },
 "B": {
  "session": "B",
  "views": [
   "IMG_7287",
   "IMG_7288",
   "IMG_7289",
   "IMG_7290",
   "IMG_7291",
   "IMG_7292",
   "IMG_7293"
  ],
  "calibration": "exif",
  "n_samples": 49702,
  "lamp_axis": [
   -0.005355918157259108,
   -0.984375,
   -0.17600333381982514
  ],
  "lamp_axis_tilt_deg": 10.141793365679865,
  "coef_L": {
   "tube_light": 0.0,
   "desk_lamp": 1.1595182660017316,
   "fairy_lights": 0.0,
   "window": 0.0,
   "ambient": 10.329415017094908,
   "lamp_bounce": 4.636251008546791,
   "tube_light_iso": 56.608201158307125
  },
  "I0_cd": {
   "tube_light": 0.0,
   "desk_lamp": 4.856978754898954,
   "fairy_lights": 0.0,
   "lamp_bounce": 19.420282811531823,
   "tube_light_iso": 237.11987852249453
  },
  "flux_lm": {
   "tube_light": 1489.863772840779,
   "tube_light_sin_part": 0.0,
   "tube_light_iso_part": 1489.863772840779,
   "desk_lamp": 15.258648775032254,
   "fairy_lights": 0.0
  },
  "window_L_fit_cd_m2": 0.0,
  "gather_scale": null,
  "window_L_measured_cd_m2": 0.0,
  "model": "const",
  "rho_wall_used": 0.75,
  "E_ambient_lux": 43.2677524447806,
  "E_ambient_note": "fitted constant indirect irradiance",
  "lamp_bounce": {
   "I0_cd": 19.420282811531823,
   "flux_lm": 61.01061781134451,
   "flux_ratio_to_lamp": 3.9984286099550483,
   "note": "upward Lambertian disk on the desk under the lamp = lamp light bounced off the white base/tray/desk"
  },
  "fit": {
   "rms_log2": 0.33141512712775484,
   "mad_log2": 0.3594768248029846,
   "bias_log2": -0.01674097694164606,
   "inlier_frac": 0.7844955937386825,
   "n": 49702,
   "r2_lin": 0.5461161505251879
  },
  "loo": {
   "IMG_7287": {
    "rms_log2": 0.3735584852781398,
    "bias_log2": -0.30477760807368226,
    "rms_log2_const_baseline": 0.42228636145591736,
    "corr_log": 0.6605175525106441,
    "n": 6000,
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.1343971020348576,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 10.001574497522059,
     "lamp_bounce": 4.314711268910323,
     "tube_light_iso": 59.45186375992382
    }
   },
   "IMG_7288": {
    "rms_log2": 0.20656548602747624,
    "bias_log2": 0.06289370947769851,
    "rms_log2_const_baseline": 0.20535080134868622,
    "corr_log": 0.6188802893268698,
    "n": 6000,
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 0.9043906777001204,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 10.475772870761661,
     "lamp_bounce": 4.717178849741625,
     "tube_light_iso": 55.40784090003962
    }
   },
   "IMG_7289": {
    "rms_log2": 0.24706811244026156,
    "bias_log2": 0.17683013938052186,
    "rms_log2_const_baseline": 0.4104270339012146,
    "corr_log": 0.4817466601817197,
    "n": 6000,
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.2565338100667232,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 10.450355345644917,
     "lamp_bounce": 5.052398525000018,
     "tube_light_iso": 60.30927493178204
    }
   },
   "IMG_7290": {
    "rms_log2": 0.39173044694952486,
    "bias_log2": -0.30040537950465734,
    "rms_log2_const_baseline": 0.845574676990509,
    "corr_log": 0.8679150293082878,
    "n": 6000,
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.4427021721671667,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 10.190650990112355,
     "lamp_bounce": 3.8142819332711784,
     "tube_light_iso": 56.99210473122299
    }
   },
   "IMG_7291": {
    "rms_log2": 0.36289324606371315,
    "bias_log2": 0.18376946210196765,
    "rms_log2_const_baseline": 0.4820445775985718,
    "corr_log": 0.20734643517770313,
    "n": 6000,
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.29108993348422,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 10.559269064144532,
     "lamp_bounce": 5.046050792751841,
     "tube_light_iso": 54.597660976386365
    }
   },
   "IMG_7292": {
    "rms_log2": 0.7121903972168603,
    "bias_log2": -0.6959373040262412,
    "rms_log2_const_baseline": 0.7007420659065247,
    "corr_log": 0.7362191896983328,
    "n": 6000,
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.5958410875641313,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 10.973717464620329,
     "lamp_bounce": 4.556455334465122,
     "tube_light_iso": 12.77325904503716
    }
   },
   "IMG_7293": {
    "rms_log2": 0.49849904520929605,
    "bias_log2": 0.49134253255365534,
    "rms_log2_const_baseline": 0.313403457403183,
    "corr_log": 0.4940463492389834,
    "n": 4090,
    "coef": {
     "tube_light": 45.843844146140086,
     "desk_lamp": 1.4410065676609678,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 10.505892255065941,
     "lamp_bounce": 4.51644061207642,
     "tube_light_iso": 41.98595004452631
    }
   }
  },
  "alternatives": {
   "lamp_axis_free_sphere": {
    "axis": [
     0.09742980138286503,
     -0.32812499999999983,
     -0.9395964123907112
    ],
    "tilt_deg": 70.84498992643627,
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 0.07786449191684747,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 10.07278352239387,
     "lamp_bounce": 5.367633351329858,
     "tube_light_iso": 58.49579823109377
    },
    "fit": {
     "rms_log2": 0.327267573252134,
     "mad_log2": 0.3444889972640931,
     "bias_log2": 0.006575186226971221,
     "inlier_frac": 0.7783187799283731,
     "n": 49702,
     "r2_lin": 0.5842781285330574
    }
   },
   "lamp_lobe_cos^0.5": {
    "axis": [
     0.3522981335853466,
     -0.890625,
     -0.28752936275671265
    ],
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 0.2861330025432371,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 10.209767409485105,
     "lamp_bounce": 5.031399909141947,
     "tube_light_iso": 57.28726789530548
    },
    "fit": {
     "rms_log2": 0.33106519621805136,
     "mad_log2": 0.3522100624841789,
     "bias_log2": 0.0017255913995974533,
     "inlier_frac": 0.7821214438050783,
     "n": 49702,
     "r2_lin": 0.5544619405156149
    }
   },
   "with_fairy_term": {
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.1595182660017316,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 10.329415017094908,
     "lamp_bounce": 4.636251008546791,
     "tube_light_iso": 56.608201158307125
    },
    "fit": {
     "rms_log2": 0.33141512712775484,
     "mad_log2": 0.3594768248029846,
     "bias_log2": -0.01674097694164606,
     "inlier_frac": 0.7844955937386825,
     "n": 49702,
     "r2_lin": 0.5461161505251879
    },
    "fairy_flux_lm_if_isotropic": 0.0
   },
   "without_window_term": {
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 1.1595182660017316,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 10.329415017094908,
     "lamp_bounce": 4.636251008546791,
     "tube_light_iso": 56.608201158307125
    },
    "fit": {
     "rms_log2": 0.33141512712775484,
     "mad_log2": 0.3594768248029846,
     "bias_log2": -0.01674097694164606,
     "inlier_frac": 0.7844955937386825,
     "n": 49702,
     "r2_lin": 0.5461161505251879
    }
   },
   "lamp_isotropic": {
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 0.04050268740532912,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 10.034205622128978,
     "lamp_bounce": 5.397742941770002,
     "tube_light_iso": 58.90778098722531
    },
    "fit": {
     "rms_log2": 0.32803311026401605,
     "mad_log2": 0.3439237161955836,
     "bias_log2": 0.0065576663917211574,
     "inlier_frac": 0.7776749426582431,
     "n": 49702,
     "r2_lin": 0.5798611213241756
    }
   },
   "without_lamp_bounce": {
    "coef": {
     "tube_light": 0.0,
     "desk_lamp": 3.8887896550618817,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 12.928726192206614,
     "lamp_bounce": 0.0,
     "tube_light_iso": 32.67355372495017
    },
    "fit": {
     "rms_log2": 0.4131369015723784,
     "mad_log2": 0.4580008077261794,
     "bias_log2": 0.05527669075717261,
     "inlier_frac": 0.7819604844875457,
     "n": 49702,
     "r2_lin": 0.18471122627562486
    }
   },
   "tube_sin_lobe_only": {
    "coef": {
     "tube_light": 67.75266079947595,
     "desk_lamp": 0.8993366830550547,
     "fairy_lights": 0.0,
     "window": 0.0,
     "ambient": 10.531188855996692,
     "lamp_bounce": 4.6012151093915366,
     "tube_light_iso": 0.0
    },
    "fit": {
     "rms_log2": 0.36793885451672187,
     "mad_log2": 0.42612515028632236,
     "bias_log2": -0.014413007309385596,
     "inlier_frac": 0.7960243048569474,
     "n": 49702,
     "r2_lin": 0.41410360405794255
    }
   },
   "ambient_only_baseline": {
    "coef": 15.428020017830205,
    "fit": {
     "rms_log2": 0.4566235719987753,
     "mad_log2": 0.581946046231411,
     "bias_log2": 0.23547205082686792,
     "inlier_frac": 0.776306788459217,
     "n": 49702,
     "r2_lin": -0.025817344215031124
    }
   }
  },
  "photometric_vs_model_by_plane_heldout": {
   "0": {
    "n": 4087,
    "E_photometric_median_lux": 87.85591888427734,
    "ratio_model_over_photometric_median": 0.6083599437047705,
    "ratio_p25": 0.5651697028697971,
    "ratio_p75": 0.6453118867562389
   },
   "2": {
    "n": 4090,
    "E_photometric_median_lux": 47.959625244140625,
    "ratio_model_over_photometric_median": 1.4057524220229887,
    "ratio_p25": 1.3399851162490752,
    "ratio_p75": 1.4618044586384678
   },
   "3": {
    "n": 31429,
    "E_photometric_median_lux": 54.95985412597656,
    "ratio_model_over_photometric_median": 0.9950219506188424,
    "ratio_p25": 0.8105536622897073,
    "ratio_p75": 1.184645755977118
   },
   "4": {
    "n": 484,
    "E_photometric_median_lux": 64.6151123046875,
    "ratio_model_over_photometric_median": 0.7754483611923593,
    "ratio_p25": 0.7181423402446628,
    "ratio_p75": 0.9013190958797259
   }
  },
  "desk_albedo_ratio_to_wall": 1.0,
  "n_samples_by_class": {
   "wall_ceiling": 40090,
   "desk_top": 0,
   "clipped_censored": 9612
  },
  "fit_by_class": {
   "wall_ceiling": {
    "rms_log2": 0.33141512712775484
   },
   "desk_top": {
    "rms_log2": null
   }
  },
  "mean_contribution_on_fit_surfaces_cd_m2": {
   "tube_light": 0.0,
   "desk_lamp": 0.4058125420693581,
   "fairy_lights": 0.0,
   "window": 0.0,
   "ambient": 10.329415017097766,
   "lamp_bounce": 2.175938030438323,
   "tube_light_iso": 1.849476553576545
  },
  "source_xyz_coef": {
   "tube_light": [
    14.384897908656722,
    15.247991134464176,
    16.832372184359336
   ],
   "desk_lamp": [
    107.1257097814115,
    86.78342917996403,
    9.270660450011297
   ],
   "ambient": [
    11.592038701646821,
    11.140337383499597,
    5.862104394761086
   ]
  },
  "lobe_flux_lm_per_cd": {
   "tube_light": 4.934788601112871,
   "tube_light_iso": 6.2831669032735356,
   "desk_lamp": 3.141592653589793,
   "fairy_lights": 12.566370614359172
  },
  "clip_check": {
   "n": 14688,
   "required_lamp_scale_median": 1.2164928145922504,
   "p25": 0.6390978683012569,
   "p75": 1.8723073690342962,
   "frac_already_consistent": 0.4002587145969499,
   "note": "factor the fitted lamp terms must be multiplied by so clipped wall pixels near the lamp reach saturation (lower bound)"
  }
 }
}
```

## Colour

```
{
 "per_image": {
  "IMG_7280": {
   "session": "A",
   "apple_awb_cct": 4899.0,
   "grey_world": {
    "cct_K": 3922.0,
    "duv": -0.0031,
    "xy": [
     0.3819,
     0.3711
    ]
   },
   "white_patch": {
    "cct_K": 4660.0,
    "duv": 0.0011,
    "xy": [
     0.3559,
     0.3621
    ]
   },
   "matte_wall_mean": {
    "cct_K": 4100.0,
    "duv": -0.0015,
    "xy": [
     0.3749,
     0.37
    ]
   },
   "grey_world_in_delivered_image": {
    "cct_K": 4940.0,
    "duv": -0.0011677543015480875
   }
  },
  "IMG_7281": {
   "session": "A",
   "apple_awb_cct": 4958.0,
   "grey_world": {
    "cct_K": 4120.0,
    "duv": -0.0015,
    "xy": [
     0.3746,
     0.3698
    ]
   },
   "white_patch": {
    "cct_K": 4900.0,
    "duv": 0.0013,
    "xy": [
     0.3482,
     0.3568
    ]
   },
   "matte_wall_mean": {
    "cct_K": 4320.0,
    "duv": -0.0004,
    "xy": [
     0.3673,
     0.3673
    ]
   },
   "grey_world_in_delivered_image": {
    "cct_K": 5140.0,
    "duv": 0.0007683468921405145
   }
  },
  "IMG_7282": {
   "session": "A",
   "apple_awb_cct": 4994.0,
   "grey_world": {
    "cct_K": 3977.0,
    "duv": -0.0038,
    "xy": [
     0.379,
     0.3677
    ]
   },
   "white_patch": {
    "cct_K": 4520.0,
    "duv": -0.0006,
    "xy": [
     0.3597,
     0.3615
    ]
   },
   "matte_wall_mean": {
    "cct_K": 4400.0,
    "duv": -0.0008,
    "xy": [
     0.3639,
     0.3641
    ]
   },
   "grey_world_in_delivered_image": {
    "cct_K": 4940.0,
    "duv": -0.0019060352974562644
   }
  },
  "IMG_7283": {
   "session": "A",
   "apple_awb_cct": 5021.0,
   "grey_world": {
    "cct_K": 3577.0,
    "duv": -0.0051,
    "xy": [
     0.3962,
     0.3749
    ]
   },
   "white_patch": {
    "cct_K": 4440.0,
    "duv": -0.0013,
    "xy": [
     0.3626,
     0.3622
    ]
   },
   "matte_wall_mean": {
    "cct_K": 4420.0,
    "duv": -0.0013,
    "xy": [
     0.3631,
     0.3625
    ]
   },
   "grey_world_in_delivered_image": {
    "cct_K": 4340.0,
    "duv": -0.003717329331778853
   }
  },
  "IMG_7284": {
   "session": "A",
   "apple_awb_cct": 4945.0,
   "grey_world": {
    "cct_K": 3952.0,
    "duv": -0.0042,
    "xy": [
     0.3798,
     0.3676
    ]
   },
   "white_patch": {
    "cct_K": 4500.0,
    "duv": -0.0013,
    "xy": [
     0.3599,
     0.3604
    ]
   },
   "matte_wall_mean": {
    "cct_K": 4240.0,
    "duv": -0.0016,
    "xy": [
     0.3694,
     0.3662
    ]
   },
   "grey_world_in_delivered_image": {
    "cct_K": 4960.0,
    "duv": -0.002293838520805618
   }
  },
  "IMG_7285": {
   "session": "A",
   "apple_awb_cct": 4887.0,
   "grey_world": {
    "cct_K": 3932.0,
    "duv": -0.0032,
    "xy": [
     0.3813,
     0.3706
    ]
   },
   "white_patch": {
    "cct_K": 4780.0,
    "duv": 0.0017,
    "xy": [
     0.3518,
     0.3603
    ]
   },
   "matte_wall_mean": {
    "cct_K": 4200.0,
    "duv": -0.0017,
    "xy": [
     0.3707,
     0.367
    ]
   },
   "grey_world_in_delivered_image": {
    "cct_K": 4960.0,
    "duv": -0.0012387871420698954
   }
  },
  "IMG_7287": {
   "session": "B",
   "apple_awb_cct": 4423.0,
   "grey_world": {
    "cct_K": 3487.0,
    "duv": -0.0037,
    "xy": [
     0.4023,
     0.3811
    ]
   },
   "white_patch": {
    "cct_K": 4580.0,
    "duv": 0.0028,
    "xy": [
     0.3593,
     0.3682
    ]
   },
   "matte_wall_mean": {
    "cct_K": 3172.0,
    "duv": -0.0028,
    "xy": [
     0.4213,
     0.3915
    ]
   },
   "grey_world_in_delivered_image": {
    "cct_K": 4740.0,
    "duv": -0.002441755699281746
   }
  },
  "IMG_7288": {
   "session": "B",
   "apple_awb_cct": 4423.0,
   "grey_world": {
    "cct_K": 3497.0,
    "duv": -0.0037,
    "xy": [
     0.4018,
     0.3808
    ]
   },
   "white_patch": {
    "cct_K": 4540.0,
    "duv": 0.0028,
    "xy": [
     0.3606,
     0.3691
    ]
   },
   "matte_wall_mean": {
    "cct_K": 3182.0,
    "duv": -0.0028,
    "xy": [
     0.4207,
     0.3915
    ]
   },
   "grey_world_in_delivered_image": {
    "cct_K": 4760.0,
    "duv": -0.0024605612251121936
   }
  },
  "IMG_7289": {
   "session": "B",
   "apple_awb_cct": 4471.0,
   "grey_world": {
    "cct_K": 3602.0,
    "duv": -0.0034,
    "xy": [
     0.3966,
     0.3787
    ]
   },
   "white_patch": {
    "cct_K": 4060.0,
    "duv": 0.0024,
    "xy": [
     0.3791,
     0.3809
    ]
   },
   "matte_wall_mean": {
    "cct_K": 3647.0,
    "duv": -0.0029,
    "xy": [
     0.3949,
     0.379
    ]
   },
   "grey_world_in_delivered_image": {
    "cct_K": 4880.0,
    "duv": -0.001976689126052551
   }
  },
  "IMG_7290": {
   "session": "B",
   "apple_awb_cct": 3400.0,
   "grey_world": {
    "cct_K": 3107.0,
    "duv": -0.0018,
    "xy": [
     0.4268,
     0.3962
    ]
   },
   "white_patch": {
    "cct_K": 3137.0,
    "duv": 0.0037,
    "xy": [
     0.4323,
     0.4118
    ]
   },
   "matte_wall_mean": {
    "cct_K": 2887.0,
    "duv": -0.001,
    "xy": [
     0.4433,
     0.4039
    ]
   },
   "grey_world_in_delivered_image": {
    "cct_K": 5640.0,
    "duv": -0.0003083815679147338
   }
  },
  "IMG_7291": {
   "session": "B",
   "apple_awb_cct": 4364.0,
   "grey_world": {
    "cct_K": 3542.0,
    "duv": -0.0026,
    "xy": [
     0.4004,
     0.3825
    ]
   },
   "white_patch": {
    "cct_K": 3967.0,
    "duv": 0.0022,
    "xy": [
     0.3836,
     0.3833
    ]
   },
   "matte_wall_mean": {
    "cct_K": 3472.0,
    "duv": -0.0012,
    "xy": [
     0.4055,
     0.3882
    ]
   },
   "grey_world_in_delivered_image": {
    "cct_K": 4880.0,
    "duv": -0.001062865616108765
   }
  },
  "IMG_7292": {
   "session": "B",
   "apple_awb_cct": 5079.0,
   "grey_world": {
    "cct_K": 4180.0,
    "duv": -0.0029,
    "xy": [
     0.3709,
     0.3646
    ]
   },
   "white_patch": {
    "cct_K": 4700.0,
    "duv": -0.0004,
    "xy": [
     0.3541,
     0.3579
    ]
   },
   "matte_wall_mean": {
    "cct_K": 4220.0,
    "duv": -0.0014,
    "xy": [
     0.37,
     0.367
    ]
   },
   "grey_world_in_delivered_image": {
    "cct_K": 5160.0,
    "duv": -0.0006682437608361888
   }
  },
  "IMG_7293": {
   "session": "B",
   "apple_awb_cct": 5067.0,
   "grey_world": {
    "cct_K": 3662.0,
    "duv": -0.0062,
    "xy": [
     0.3912,
     0.3698
    ]
   },
   "white_patch": {
    "cct_K": 4700.0,
    "duv": -0.0001,
    "xy": [
     0.3541,
     0.3584
    ]
   },
   "matte_wall_mean": {
    "cct_K": 4460.0,
    "duv": -0.0004,
    "xy": [
     0.3619,
     0.3635
    ]
   },
   "grey_world_in_delivered_image": {
    "cct_K": 4440.0,
    "duv": -0.00485501124473182
   }
  }
 },
 "per_source": {
  "A": {
   "tube_light": {
    "cct_K": 4400.0,
    "duv": -0.0218,
    "xy": [
     0.355,
     0.3184
    ],
    "mired": 227.3
   },
   "desk_lamp": {
    "cct_K": null,
    "note": "not resolved (zero/negative channel)"
   },
   "ambient": {
    "cct_K": 3912.0,
    "duv": 0.0011,
    "xy": [
     0.3853,
     0.3821
    ],
    "mired": 255.6,
    "dominance_patch": {
     "cct_K": 4220.0,
     "duv": -0.0013,
     "n_px": 23525,
     "share_thr": 0.75
    }
   }
  },
  "B": {
   "tube_light": {
    "cct_K": 6680.0,
    "duv": 0.0043,
    "xy": [
     0.3096,
     0.3282
    ],
    "mired": 149.7
   },
   "desk_lamp": {
    "cct_K": 2082.0,
    "duv": 0.004,
    "xy": [
     0.5272,
     0.4271
    ],
    "mired": 480.3
   },
   "ambient": {
    "cct_K": 3487.0,
    "duv": -0.0006,
    "xy": [
     0.4054,
     0.3896
    ],
    "mired": 286.8,
    "dominance_patch": {
     "cct_K": 3637.0,
     "duv": -0.0016,
     "n_px": 20885,
     "share_thr": 0.75
    }
   }
  }
 },
 "notes": [],
 "halo_patches": {
  "IMG_7280": {
   "tube_halo": {
    "cct_K": 4920.0,
    "duv": 0.0001,
    "n_px": 11019,
    "cct_in_delivered_image_K": 6520.0
   },
   "lamp_halo": {
    "cct_K": 3272.0,
    "duv": -0.0028,
    "n_px": 3546,
    "cct_in_delivered_image_K": 3952.0
   },
   "far_wall": {
    "cct_K": 3647.0,
    "duv": -0.0015,
    "n_px": 2368,
    "cct_in_delivered_image_K": 4480.0
   },
   "mired_lamp_minus_tube_same_photo": 102.4
  },
  "IMG_7281": {
   "tube_halo": {
    "cct_K": 4720.0,
    "duv": 0.0013,
    "n_px": 1502,
    "cct_in_delivered_image_K": 6060.0
   },
   "lamp_halo": {
    "cct_K": 3302.0,
    "duv": -0.002,
    "n_px": 448,
    "cct_in_delivered_image_K": 3947.0
   },
   "far_wall": {
    "cct_K": 4320.0,
    "duv": -0.001,
    "n_px": 23180,
    "cct_in_delivered_image_K": 5480.0
   },
   "mired_lamp_minus_tube_same_photo": 91.0
  },
  "IMG_7282": {
   "far_wall": {
    "cct_K": 4380.0,
    "duv": -0.0009,
    "n_px": 39772,
    "cct_in_delivered_image_K": 5520.0
   }
  },
  "IMG_7283": {
   "far_wall": {
    "cct_K": 4420.0,
    "duv": -0.0013,
    "n_px": 24889,
    "cct_in_delivered_image_K": 5540.0
   }
  },
  "IMG_7284": {
   "far_wall": {
    "cct_K": 4260.0,
    "duv": -0.0014,
    "n_px": 82466,
    "cct_in_delivered_image_K": 5400.0
   }
  },
  "IMG_7285": {
   "tube_halo": {
    "cct_K": 5080.0,
    "duv": 0.0004,
    "n_px": 19791,
    "cct_in_delivered_image_K": 6840.0
   },
   "lamp_halo": {
    "cct_K": 3187.0,
    "duv": -0.0026,
    "n_px": 5614,
    "cct_in_delivered_image_K": 3837.0
   },
   "far_wall": {
    "cct_K": 3637.0,
    "duv": -0.0021,
    "n_px": 531,
    "cct_in_delivered_image_K": 4480.0
   },
   "mired_lamp_minus_tube_same_photo": 116.9
  },
  "IMG_7287": {
   "lamp_halo": {
    "cct_K": 2987.0,
    "duv": -0.0028,
    "n_px": 41348,
    "cct_in_delivered_image_K": 3847.0
   },
   "far_wall": {
    "cct_K": 3762.0,
    "duv": 0.0003,
    "n_px": 6946,
    "cct_in_delivered_image_K": 5120.0
   }
  },
  "IMG_7288": {
   "lamp_halo": {
    "cct_K": 3002.0,
    "duv": -0.0027,
    "n_px": 42528,
    "cct_in_delivered_image_K": 3867.0
   },
   "far_wall": {
    "cct_K": 3752.0,
    "duv": 0.0001,
    "n_px": 6938,
    "cct_in_delivered_image_K": 5120.0
   }
  },
  "IMG_7289": {
   "lamp_halo": {
    "cct_K": 3122.0,
    "duv": -0.0036,
    "n_px": 10443,
    "cct_in_delivered_image_K": 4040.0
   }
  },
  "IMG_7290": {
   "lamp_halo": {
    "cct_K": 2987.0,
    "duv": -0.0002,
    "n_px": 30477,
    "cct_in_delivered_image_K": 5120.0
   },
   "far_wall": {
    "cct_K": 4640.0,
    "duv": 0.0058,
    "n_px": 781,
    "cct_in_delivered_image_K": 12260.0
   }
  },
  "IMG_7291": {
   "lamp_halo": {
    "cct_K": 3102.0,
    "duv": -0.0022,
    "n_px": 27271,
    "cct_in_delivered_image_K": 4080.0
   },
   "far_wall": {
    "cct_K": 3747.0,
    "duv": -0.0001,
    "n_px": 9735,
    "cct_in_delivered_image_K": 5200.0
   }
  },
  "IMG_7292": {
   "far_wall": {
    "cct_K": 4240.0,
    "duv": -0.0014,
    "n_px": 58100,
    "cct_in_delivered_image_K": 5220.0
   }
  },
  "IMG_7293": {
   "far_wall": {
    "cct_K": 4460.0,
    "duv": -0.0004,
    "n_px": 4350,
    "cct_in_delivered_image_K": 5540.0
   }
  }
 }
}
```

## Illuminance

```
{
 "points": {
  "desk_top_centre": [
   -0.075,
   0.789,
   -1.265
  ],
  "desk_top_under_lamp": [
   -0.89,
   0.789,
   -1.653
  ],
  "desk_top_30cm_right_of_lamp": [
   -0.59,
   0.789,
   -1.647
  ],
  "subject_1.2m": [
   -0.498,
   1.2,
   -0.766
  ],
  "wall_behind_desk": [
   -0.539,
   1.2,
   -1.707
  ]
 },
 "directions": {
  "toward_desk_wall": [
   0.022,
   -0.0,
   -1.0
  ],
  "toward_room": [
   -0.022,
   0.0,
   1.0
  ],
  "side_plus": [
   1.0,
   -0.0,
   0.022
  ],
  "note": "side_plus = up x toward_room"
 },
 "A": {
  "desk_top_under_lamp (horizontal) / up": {
   "total_lux": 148.8,
   "tube_light": 20.3,
   "desk_lamp": 87.1,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.0,
   "window": 0.0,
   "ambient": 41.4
  },
  "desk_top_30cm_right_of_lamp (horizontal) / up": {
   "total_lux": 86.6,
   "tube_light": 27.6,
   "desk_lamp": 17.6,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.0,
   "window": 0.0,
   "ambient": 41.4
  },
  "desk_top_centre (horizontal) / up": {
   "total_lux": 69.3,
   "tube_light": 27.4,
   "desk_lamp": 0.5,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.0,
   "window": 0.0,
   "ambient": 41.4
  },
  "wall_behind_desk @1.2m (vertical) / wall": {
   "total_lux": 42.1,
   "tube_light": 0.0,
   "desk_lamp": 0.0,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.6,
   "window": 0.2,
   "ambient": 41.4
  },
  "subject @1.2m / face_toward_desk_wall": {
   "total_lux": 74.5,
   "tube_light": 33.0,
   "desk_lamp": 0.0,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.1,
   "window": 0.0,
   "ambient": 41.4
  },
  "subject @1.2m / face_toward_room": {
   "total_lux": 41.4,
   "tube_light": 0.0,
   "desk_lamp": 0.0,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.0,
   "window": 0.0,
   "ambient": 41.4
  },
  "subject @1.2m / face_side_plus": {
   "total_lux": 65.8,
   "tube_light": 24.4,
   "desk_lamp": 0.0,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.0,
   "window": 0.0,
   "ambient": 41.4
  },
  "subject @1.2m / face_side_minus": {
   "total_lux": 41.4,
   "tube_light": 0.0,
   "desk_lamp": 0.0,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.0,
   "window": 0.0,
   "ambient": 41.4
  },
  "subject @1.2m / up": {
   "total_lux": 75.0,
   "tube_light": 33.6,
   "desk_lamp": 0.0,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.0,
   "window": 0.0,
   "ambient": 41.4
  },
  "surface_checks_A_vs_B": {
   "wall0 n=[-1.0, -0.0, -0.02] @ [2.21, 1.2, -0.71]": {
    "photometric_E_lux": 76.2,
    "photometric_per_view": [
     {
      "view": "IMG_7284",
      "L_cd_m2": 18.18,
      "E_lux": 76.2,
      "n_px": 7342
     }
    ],
    "model_E_lux": 63.2,
    "model_parts": {
     "tube_light": 21.6,
     "desk_lamp": 0.0,
     "fairy_lights": 0.0,
     "lamp_bounce": 0.0,
     "window": 0.2,
     "ambient": 41.4
    },
    "ratio_model_over_photometric": 0.829
   },
   "wall2 n=[0.02, -0.0, -1.0] @ [-0.54, 1.2, 1.29]": {
    "photometric_E_lux": null,
    "photometric_per_view": [],
    "model_E_lux": 54.7,
    "model_parts": {
     "tube_light": 12.3,
     "desk_lamp": 0.0,
     "fairy_lights": 0.0,
     "lamp_bounce": 0.0,
     "window": 1.1,
     "ambient": 41.4
    },
    "ratio_model_over_photometric": null
   },
   "wall3 n=[-0.02, 0.0, 1.0] @ [-0.48, 1.2, -1.8]": {
    "photometric_E_lux": null,
    "photometric_per_view": [],
    "model_E_lux": 41.4,
    "model_parts": {
     "tube_light": 0.0,
     "desk_lamp": 0.0,
     "fairy_lights": 0.0,
     "lamp_bounce": 0.0,
     "window": 0.0,
     "ambient": 41.4
    },
    "ratio_model_over_photometric": null
   },
   "wall4 n=[-0.02, 0.0, 1.0] @ [-0.48, 1.2, -1.71]": {
    "photometric_E_lux": null,
    "photometric_per_view": [],
    "model_E_lux": 41.8,
    "model_parts": {
     "tube_light": 0.0,
     "desk_lamp": 0.0,
     "fairy_lights": 0.0,
     "lamp_bounce": 0.3,
     "window": 0.1,
     "ambient": 41.4
    },
    "ratio_model_over_photometric": null
   },
   "ceiling6 n=[0.0, -1.0, 0.0] @ [-0.5, 2.84, -0.77]": {
    "photometric_E_lux": null,
    "photometric_per_view": [],
    "model_E_lux": 41.4,
    "model_parts": {
     "tube_light": 0.0,
     "desk_lamp": 0.0,
     "fairy_lights": 0.0,
     "lamp_bounce": 0.0,
     "window": 0.0,
     "ambient": 41.4
    },
    "ratio_model_over_photometric": null
   }
  }
 },
 "B": {
  "desk_top_under_lamp (horizontal) / up": {
   "total_lux": 118.6,
   "tube_light": 33.2,
   "desk_lamp": 42.1,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.0,
   "window": 0.0,
   "ambient": 43.3
  },
  "desk_top_30cm_right_of_lamp (horizontal) / up": {
   "total_lux": 92.5,
   "tube_light": 45.2,
   "desk_lamp": 4.1,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.0,
   "window": 0.0,
   "ambient": 43.3
  },
  "desk_top_centre (horizontal) / up": {
   "total_lux": 88.2,
   "tube_light": 44.8,
   "desk_lamp": 0.1,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.0,
   "window": 0.0,
   "ambient": 43.3
  },
  "wall_behind_desk @1.2m (vertical) / wall": {
   "total_lux": 50.2,
   "tube_light": 0.0,
   "desk_lamp": 0.0,
   "fairy_lights": 0.0,
   "lamp_bounce": 6.9,
   "window": 0.0,
   "ambient": 43.3
  },
  "subject @1.2m / face_toward_desk_wall": {
   "total_lux": 98.0,
   "tube_light": 54.0,
   "desk_lamp": 0.0,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.7,
   "window": 0.0,
   "ambient": 43.3
  },
  "subject @1.2m / face_toward_room": {
   "total_lux": 43.3,
   "tube_light": 0.0,
   "desk_lamp": 0.0,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.0,
   "window": 0.0,
   "ambient": 43.3
  },
  "subject @1.2m / face_side_plus": {
   "total_lux": 83.2,
   "tube_light": 40.0,
   "desk_lamp": 0.0,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.0,
   "window": 0.0,
   "ambient": 43.3
  },
  "subject @1.2m / face_side_minus": {
   "total_lux": 43.5,
   "tube_light": 0.0,
   "desk_lamp": 0.0,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.2,
   "window": 0.0,
   "ambient": 43.3
  },
  "subject @1.2m / up": {
   "total_lux": 98.2,
   "tube_light": 55.0,
   "desk_lamp": 0.0,
   "fairy_lights": 0.0,
   "lamp_bounce": 0.0,
   "window": 0.0,
   "ambient": 43.3
  },
  "surface_checks_A_vs_B": {
   "wall0 n=[-1.0, -0.0, -0.02] @ [2.21, 1.2, -0.71]": {
    "photometric_E_lux": 97.5,
    "photometric_per_view": [
     {
      "view": "IMG_7292",
      "L_cd_m2": 23.28,
      "E_lux": 97.5,
      "n_px": 8015
     }
    ],
    "model_E_lux": 78.6,
    "model_parts": {
     "tube_light": 35.3,
     "desk_lamp": 0.0,
     "fairy_lights": 0.0,
     "lamp_bounce": 0.1,
     "window": 0.0,
     "ambient": 43.3
    },
    "ratio_model_over_photometric": 0.806
   },
   "wall2 n=[0.02, -0.0, -1.0] @ [-0.54, 1.2, 1.29]": {
    "photometric_E_lux": null,
    "photometric_per_view": [],
    "model_E_lux": 63.3,
    "model_parts": {
     "tube_light": 20.1,
     "desk_lamp": 0.0,
     "fairy_lights": 0.0,
     "lamp_bounce": 0.0,
     "window": 0.0,
     "ambient": 43.3
    },
    "ratio_model_over_photometric": null
   },
   "wall3 n=[-0.02, 0.0, 1.0] @ [-0.48, 1.2, -1.8]": {
    "photometric_E_lux": null,
    "photometric_per_view": [],
    "model_E_lux": 43.3,
    "model_parts": {
     "tube_light": 0.0,
     "desk_lamp": 0.0,
     "fairy_lights": 0.0,
     "lamp_bounce": 0.0,
     "window": 0.0,
     "ambient": 43.3
    },
    "ratio_model_over_photometric": null
   },
   "wall4 n=[-0.02, 0.0, 1.0] @ [-0.48, 1.2, -1.71]": {
    "photometric_E_lux": null,
    "photometric_per_view": [],
    "model_E_lux": 47.4,
    "model_parts": {
     "tube_light": 0.0,
     "desk_lamp": 0.0,
     "fairy_lights": 0.0,
     "lamp_bounce": 4.2,
     "window": 0.0,
     "ambient": 43.3
    },
    "ratio_model_over_photometric": null
   },
   "ceiling6 n=[0.0, -1.0, 0.0] @ [-0.5, 2.84, -0.77]": {
    "photometric_E_lux": null,
    "photometric_per_view": [],
    "model_E_lux": 43.3,
    "model_parts": {
     "tube_light": 0.0,
     "desk_lamp": 0.0,
     "fairy_lights": 0.0,
     "lamp_bounce": 0.0,
     "window": 0.0,
     "ambient": 43.3
    },
    "ratio_model_over_photometric": null
   }
  }
 }
}
```

## Re-render

```
{
 "IMG_7280": {
  "all_pixels_albedo_from_other_views": {
   "median_abs_log2": 0.20231492044458857,
   "frac_within_0p5ev": 0.7570218183898744,
   "coverage": 0.9485212385607837
  },
  "matte_pixels_shading_only": {
   "median_abs_log2": 0.12373486384190702,
   "bias_log2": 0.044076983727740465
  }
 },
 "IMG_7285": {
  "all_pixels_albedo_from_other_views": {
   "median_abs_log2": 0.27153495185911586,
   "frac_within_0p5ev": 0.6610843227491905,
   "coverage": 0.9280548820835524
  },
  "matte_pixels_shading_only": {
   "median_abs_log2": 0.19975256013304485,
   "bias_log2": 0.13757629166019078
  }
 }
}
```
