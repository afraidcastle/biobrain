# Integrated pathways pilot (16k continued training) — results

Generated 2026-12-23T16:44:37Z · card `t_d4b2ea2b` · protocol `pathways_16k_protocol.md`

## Base reproduction (merged 16k cortex on frozen v1)

- reproduced: **True** · checks: {'cloze_open_correct': True, 'cloze_open_nll': True, 'cloze_mc_correct': True, 'paraphrase_correct': True, 'paraphrase_nll': True, 'lm_block_bpb': True}
- observed: {"cloze_open": {"n": 144, "correct": 4, "mean_nll_per_token": 6.4178}, "cloze_mc": {"n": 144, "correct": 104}, "paraphrase": {"n": 144, "correct": 0, "mean_nll_per_token": 11.5577}, "lm_block": {"n_blocks": 12, "bpb": 1.3507, "top1": 0.3295}}

## Dose / optimisation (identical across conditions)

- 9120 steps x 16 x 256 = 37,355,520 tokens (10.0% of base budget) · lr 3e-05 · anchor 0.001 · seed 20261223 · frozen v1 sha verified before/after: True

## Conditions (frozen v1)

| condition | open k/144 | open NLL | first-tok | MC k/144 | paraphrase k/144 | lm_block BPB | val ΔNLL | guard | added params |
|---|---|---|---|---|---|---|---|---|---|
| base | 4/144 | 6.4178 | 4/144 | 104/144 | 0/144 | 1.3507 | — | — | — |
| c0_ntp | 5/144 | 6.4385 | 5/144 | 101/144 | 0/144 | 1.3464 | -0.0145 | True | 0 |
| c1_objective | 3/144 | 6.4247 | 3/144 | 106/144 | 0/144 | 1.3549 | +0.0126 | True | 0 |
| c2_copy | 3/144 | 6.4294 | 3/144 | 105/144 | 0/144 | 1.3533 | +0.0089 | True | 66561 |
| c3_retro | 5/144 | 6.4275 | 5/144 | 100/144 | 0/144 | 1.3454 | -0.0167 | True | 578562 |
| c3_random | 5/144 | 6.4380 | 5/144 | 101/144 | 0/144 | 1.3464 | -0.0145 | True | 578562 |
| c3_wrongbook | 5/144 | 6.4382 | 5/144 | 101/144 | 0/144 | 1.3464 | -0.0145 | True | 578562 |
| c3_noretrieval | 5/144 | 6.4385 | 5/144 | 101/144 | 0/144 | 1.3464 | -0.0145 | True | 578562 |
| c2_copy@gate1 | 0/144 | 46.0517 | 0/144 | 30/144 | 0/144 | 10.8486 | — | — | 66561 |
| c2_copy@gateoff | 3/144 | 6.4173 | 3/144 | 105/144 | 0/144 | 1.3547 | — | — | 66561 |
| c3_retro@none | 5/144 | 6.4347 | 5/144 | 101/144 | 0/144 | 1.3466 | — | — | 578562 |
| c3_retro@random | 5/144 | 6.4298 | 5/144 | 100/144 | 0/144 | 1.3467 | — | — | 578562 |
| c3_retro@wrongbook | 5/144 | 6.4349 | 5/144 | 101/144 | 0/144 | 1.3460 | — | — | 578562 |

## Primary family: cloze_open, arm vs matched C0 (Holm m=3)

| comparison | top-1 diff pp | cluster CI pp | task CI pp | McNemar p | Holm p | sign-flip p | NLL diff | NLL cluster CI |
|---|---|---|---|---|---|---|---|---|
| c1_objective vs c0_ntp vs c0_ntp | -1.39 | [-6.25, 2.083] | [-4.167, 1.389] | 0.625 | 1.0 | 1.0 | -0.0138 | [-0.06374, 0.03598] |
| c2_copy vs c0_ntp vs c0_ntp | -1.39 | [-6.25, 2.083] | [-4.167, 1.389] | 0.625 | 1.0 | 1.0 | -0.0090 | [-0.04814, 0.02983] |
| c3_retro vs c0_ntp vs c0_ntp | +0.00 | [0.0, 0.0] | [0.0, 0.0] | 1.0 | 1.0 | 1.0 | -0.0109 | [-0.02066, 0.00208] |

## Content-specific controls (frozen v1 cloze_open)

| pair | top-1 diff pp | cluster CI pp | McNemar p | Holm p | NLL diff | NLL cluster CI |
|---|---|---|---|---|---|---|
| c3_retro vs c3_random | +0.00 | [0.0, 0.0] | 1.0 | 1.0 | -0.0105 | [-0.02018, 0.00231] |
| c3_retro vs c3_wrongbook | +0.00 | [0.0, 0.0] | 1.0 | 1.0 | -0.0107 | [-0.02039, 0.00198] |
| c3_retro vs c3_noretrieval | +0.00 | [0.0, 0.0] | 1.0 | 1.0 | -0.0109 | [-0.02066, 0.00208] |

## Eval-time plug-in controls (same checkpoint, different gate/retrieval at eval)

| plug-in vs trained mode | top-1 diff pp | cluster CI pp | McNemar p | NLL diff | NLL cluster CI |
|---|---|---|---|---|---|
| c2_copy (trained) vs c2_copy@gateoff | +0.00 | [0.0, 0.0] | 1.0 | +0.0122 | [0.01112, 0.01329] |
| c2_copy (trained) vs c2_copy@gate1 | +2.08 | [0.0, 4.861] | 0.25 | -39.6223 | [-39.93307, -39.26356] |
| c3_retro (trained) vs c3_retro@random | +0.00 | [0.0, 0.0] | 1.0 | -0.0022 | [-0.02102, 0.01852] |
| c3_retro (trained) vs c3_retro@wrongbook | +0.00 | [0.0, 0.0] | 1.0 | -0.0073 | [-0.0221, 0.01572] |
| c3_retro (trained) vs c3_retro@none | +0.00 | [0.0, 0.0] | 1.0 | -0.0071 | [-0.01937, 0.01051] |

## Pre-registered bars

| arm | top-1 CI>0 | McNemar Holm p<.05 | label | NLL gain | content-specific | plug-in consistent | retention | bar |
|---|---|---|---|---|---|---|---|---|
| c1_objective | False | False | not_cleared | False | False | None | True | **honest_negative_not_cleared** |
| c2_copy | False | False | not_cleared | False | False | False | True | **honest_negative_not_cleared** |
| c3_retro | False | False | not_cleared | False | False | False | True | **honest_negative_not_cleared** |

## Copyable / retrievable coverage diagnostics (pre-claim)

```json
{
 "base": {
  "prompt_copy_coverage": {
   "cloze_open": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0
   },
   "cloze_mc": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0,
    "any_candidate_span_in_prompt": 0
   },
   "paraphrase": {
    "n": 144,
    "gold_span_in_prompt": 1,
    "gold_span_in_prompt_rate": 0.0069,
    "gold_first_token_in_prompt": 1,
    "gold_first_token_in_prompt_rate": 0.0069
   },
   "lm_block": {
    "n_blocks": 12,
    "next_token_in_window_rate": 0.9978
   }
  }
 },
 "c0_ntp": {
  "prompt_copy_coverage": {
   "cloze_open": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0
   },
   "cloze_mc": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0,
    "any_candidate_span_in_prompt": 0
   },
   "paraphrase": {
    "n": 144,
    "gold_span_in_prompt": 1,
    "gold_span_in_prompt_rate": 0.0069,
    "gold_first_token_in_prompt": 1,
    "gold_first_token_in_prompt_rate": 0.0069
   },
   "lm_block": {
    "n_blocks": 12,
    "next_token_in_window_rate": 0.9978
   }
  }
 },
 "c1_objective": {
  "prompt_copy_coverage": {
   "cloze_open": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0
   },
   "cloze_mc": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0,
    "any_candidate_span_in_prompt": 0
   },
   "paraphrase": {
    "n": 144,
    "gold_span_in_prompt": 1,
    "gold_span_in_prompt_rate": 0.0069,
    "gold_first_token_in_prompt": 1,
    "gold_first_token_in_prompt_rate": 0.0069
   },
   "lm_block": {
    "n_blocks": 12,
    "next_token_in_window_rate": 0.9978
   }
  }
 },
 "c2_copy": {
  "prompt_copy_coverage": {
   "cloze_open": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0
   },
   "cloze_mc": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0,
    "any_candidate_span_in_prompt": 0
   },
   "paraphrase": {
    "n": 144,
    "gold_span_in_prompt": 1,
    "gold_span_in_prompt_rate": 0.0069,
    "gold_first_token_in_prompt": 1,
    "gold_first_token_in_prompt_rate": 0.0069
   },
   "lm_block": {
    "n_blocks": 12,
    "next_token_in_window_rate": 0.9978
   }
  }
 },
 "c2_copy@gate1": {
  "prompt_copy_coverage": {
   "cloze_open": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0
   },
   "cloze_mc": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0,
    "any_candidate_span_in_prompt": 0
   },
   "paraphrase": {
    "n": 144,
    "gold_span_in_prompt": 1,
    "gold_span_in_prompt_rate": 0.0069,
    "gold_first_token_in_prompt": 1,
    "gold_first_token_in_prompt_rate": 0.0069
   },
   "lm_block": {
    "n_blocks": 12,
    "next_token_in_window_rate": 0.9978
   }
  }
 },
 "c2_copy@gateoff": {
  "prompt_copy_coverage": {
   "cloze_open": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0
   },
   "cloze_mc": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0,
    "any_candidate_span_in_prompt": 0
   },
   "paraphrase": {
    "n": 144,
    "gold_span_in_prompt": 1,
    "gold_span_in_prompt_rate": 0.0069,
    "gold_first_token_in_prompt": 1,
    "gold_first_token_in_prompt_rate": 0.0069
   },
   "lm_block": {
    "n_blocks": 12,
    "next_token_in_window_rate": 0.9978
   }
  }
 },
 "c3_noretrieval": {
  "prompt_copy_coverage": {
   "cloze_open": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0
   },
   "cloze_mc": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0,
    "any_candidate_span_in_prompt": 0
   },
   "paraphrase": {
    "n": 144,
    "gold_span_in_prompt": 1,
    "gold_span_in_prompt_rate": 0.0069,
    "gold_first_token_in_prompt": 1,
    "gold_first_token_in_prompt_rate": 0.0069
   },
   "lm_block": {
    "n_blocks": 12,
    "next_token_in_window_rate": 0.9978
   }
  }
 },
 "c3_random": {
  "prompt_copy_coverage": {
   "cloze_open": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0
   },
   "cloze_mc": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0,
    "any_candidate_span_in_prompt": 0
   },
   "paraphrase": {
    "n": 144,
    "gold_span_in_prompt": 1,
    "gold_span_in_prompt_rate": 0.0069,
    "gold_first_token_in_prompt": 1,
    "gold_first_token_in_prompt_rate": 0.0069
   },
   "lm_block": {
    "n_blocks": 12,
    "next_token_in_window_rate": 0.9978
   }
  },
  "retrieved_copy_coverage": {
   "random": {
    "cloze_open": {
     "n": 144,
     "gold_span_in_retrieved": 0,
     "gold_span_in_retrieved_rate": 0.0,
     "gold_first_token_in_retrieved": 0,
     "gold_first_token_in_retrieved_rate": 0.0
    },
    "cloze_mc": {
     "n": 144,
     "gold_span_in_retrieved": 0,
     "gold_span_in_retrieved_rate": 0.0,
     "gold_first_token_in_retrieved": 0,
     "gold_first_token_in_retrieved_rate": 0.0
    },
    "paraphrase": {
     "n": 144,
     "gold_span_in_retrieved": 1,
     "gold_span_in_retrieved_rate": 0.0069,
     "gold_first_token_in_retrieved": 2,
     "gold_first_token_in_retrieved_rate": 0.0139
    }
   }
  }
 },
 "c3_retro": {
  "prompt_copy_coverage": {
   "cloze_open": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0
   },
   "cloze_mc": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0,
    "any_candidate_span_in_prompt": 0
   },
   "paraphrase": {
    "n": 144,
    "gold_span_in_prompt": 1,
    "gold_span_in_prompt_rate": 0.0069,
    "gold_first_token_in_prompt": 1,
    "gold_first_token_in_prompt_rate": 0.0069
   },
   "lm_block": {
    "n_blocks": 12,
    "next_token_in_window_rate": 0.9978
   }
  },
  "retrieved_copy_coverage": {
   "true": {
    "cloze_open": {
     "n": 144,
     "gold_span_in_retrieved": 1,
     "gold_span_in_retrieved_rate": 0.0069,
     "gold_first_token_in_retrieved": 2,
     "gold_first_token_in_retrieved_rate": 0.0139
    },
    "cloze_mc": {
     "n": 144,
     "gold_span_in_retrieved": 1,
     "gold_span_in_retrieved_rate": 0.0069,
     "gold_first_token_in_retrieved": 2,
     "gold_first_token_in_retrieved_rate": 0.0139
    },
    "paraphrase": {
     "n": 144,
     "gold_span_in_retrieved": 0,
     "gold_span_in_retrieved_rate": 0.0,
     "gold_first_token_in_retrieved": 2,
     "gold_first_token_in_retrieved_rate": 0.0139
    }
   }
  }
 },
 "c3_retro@none": {
  "prompt_copy_coverage": {
   "cloze_open": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0
   },
   "cloze_mc": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0,
    "any_candidate_span_in_prompt": 0
   },
   "paraphrase": {
    "n": 144,
    "gold_span_in_prompt": 1,
    "gold_span_in_prompt_rate": 0.0069,
    "gold_first_token_in_prompt": 1,
    "gold_first_token_in_prompt_rate": 0.0069
   },
   "lm_block": {
    "n_blocks": 12,
    "next_token_in_window_rate": 0.9978
   }
  }
 },
 "c3_retro@random": {
  "prompt_copy_coverage": {
   "cloze_open": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0
   },
   "cloze_mc": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0,
    "any_candidate_span_in_prompt": 0
   },
   "paraphrase": {
    "n": 144,
    "gold_span_in_prompt": 1,
    "gold_span_in_prompt_rate": 0.0069,
    "gold_first_token_in_prompt": 1,
    "gold_first_token_in_prompt_rate": 0.0069
   },
   "lm_block": {
    "n_blocks": 12,
    "next_token_in_window_rate": 0.9978
   }
  },
  "retrieved_copy_coverage": {
   "random": {
    "cloze_open": {
     "n": 144,
     "gold_span_in_retrieved": 0,
     "gold_span_in_retrieved_rate": 0.0,
     "gold_first_token_in_retrieved": 0,
     "gold_first_token_in_retrieved_rate": 0.0
    },
    "cloze_mc": {
     "n": 144,
     "gold_span_in_retrieved": 0,
     "gold_span_in_retrieved_rate": 0.0,
     "gold_first_token_in_retrieved": 0,
     "gold_first_token_in_retrieved_rate": 0.0
    },
    "paraphrase": {
     "n": 144,
     "gold_span_in_retrieved": 1,
     "gold_span_in_retrieved_rate": 0.0069,
     "gold_first_token_in_retrieved": 2,
     "gold_first_token_in_retrieved_rate": 0.0139
    }
   }
  }
 },
 "c3_retro@wrongbook": {
  "prompt_copy_coverage": {
   "cloze_open": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0
   },
   "cloze_mc": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0,
    "any_candidate_span_in_prompt": 0
   },
   "paraphrase": {
    "n": 144,
    "gold_span_in_prompt": 1,
    "gold_span_in_prompt_rate": 0.0069,
    "gold_first_token_in_prompt": 1,
    "gold_first_token_in_prompt_rate": 0.0069
   },
   "lm_block": {
    "n_blocks": 12,
    "next_token_in_window_rate": 0.9978
   }
  },
  "retrieved_copy_coverage": {
   "wrongbook": {
    "cloze_open": {
     "n": 144,
     "gold_span_in_retrieved": 0,
     "gold_span_in_retrieved_rate": 0.0,
     "gold_first_token_in_retrieved": 1,
     "gold_first_token_in_retrieved_rate": 0.0069
    },
    "cloze_mc": {
     "n": 144,
     "gold_span_in_retrieved": 0,
     "gold_span_in_retrieved_rate": 0.0,
     "gold_first_token_in_retrieved": 1,
     "gold_first_token_in_retrieved_rate": 0.0069
    },
    "paraphrase": {
     "n": 144,
     "gold_span_in_retrieved": 2,
     "gold_span_in_retrieved_rate": 0.0139,
     "gold_first_token_in_retrieved": 2,
     "gold_first_token_in_retrieved_rate": 0.0139
    }
   }
  }
 },
 "c3_wrongbook": {
  "prompt_copy_coverage": {
   "cloze_open": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0
   },
   "cloze_mc": {
    "n": 144,
    "gold_span_in_prompt": 0,
    "gold_span_in_prompt_rate": 0.0,
    "gold_first_token_in_prompt": 0,
    "gold_first_token_in_prompt_rate": 0.0,
    "any_candidate_span_in_prompt": 0
   },
   "paraphrase": {
    "n": 144,
    "gold_span_in_prompt": 1,
    "gold_span_in_prompt_rate": 0.0069,
    "gold_first_token_in_prompt": 1,
    "gold_first_token_in_prompt_rate": 0.0069
   },
   "lm_block": {
    "n_blocks": 12,
    "next_token_in_window_rate": 0.9978
   }
  },
  "retrieved_copy_coverage": {
   "wrongbook": {
    "cloze_open": {
     "n": 144,
     "gold_span_in_retrieved": 0,
     "gold_span_in_retrieved_rate": 0.0,
     "gold_first_token_in_retrieved": 1,
     "gold_first_token_in_retrieved_rate": 0.0069
    },
    "cloze_mc": {
     "n": 144,
     "gold_span_in_retrieved": 0,
     "gold_span_in_retrieved_rate": 0.0,
     "gold_first_token_in_retrieved": 1,
     "gold_first_token_in_retrieved_rate": 0.0069
    },
    "paraphrase": {
     "n": 144,
     "gold_span_in_retrieved": 2,
     "gold_span_in_retrieved_rate": 0.0139,
     "gold_first_token_in_retrieved": 2,
     "gold_first_token_in_retrieved_rate": 0.0139
    }
   }
  }
 }
}
```

## Verdict

- any arm cleared: **False** · v2 evaluated: False · v2 eligible: False
- summary: c1_objective: honest_negative_not_cleared; c2_copy: honest_negative_not_cleared; c3_retro: honest_negative_not_cleared — no arm cleared the pre-registered v1 bar (honest negative; v2 not run)

## Reproduce / download

- rental: `bash rental_pathways_run.sh` (see `PATHWAYS_RUNBOOK.md`)
- local check: `python3.13 -m unittest tests.test_pathways_16k -v`

