pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
echo "torch==2.6.0" > ~/constraints.txt
pip install -c ~/constraints.txt -U transformers peft bitsandbytes accelerate datasets trl lm-eval sentencepiece
