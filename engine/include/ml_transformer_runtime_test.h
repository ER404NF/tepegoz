#ifndef ML_TRANSFORMER_RUNTIME_TEST_H
#define ML_TRANSFORMER_RUNTIME_TEST_H

#include "ml_status.h"

ml_status ml_run_transformer_workspace_tests(void);
ml_status ml_run_transformer_block_forward_tests(void);
ml_status ml_run_transformer_model_forward_tests(void);
ml_status ml_run_transformer_backward_tests(void);
ml_status ml_run_transformer_training_tests(void);
ml_status ml_run_transformer_checkpoint_roundtrip_tests(void);
ml_status ml_run_transformer_checkpoint_corruption_tests(void);
ml_status ml_run_transformer_checkpoint_resume_tests(void);
ml_status ml_run_transformer_checkpoint_tests(void);
ml_status ml_run_transformer_inference_tests(void);

#endif
