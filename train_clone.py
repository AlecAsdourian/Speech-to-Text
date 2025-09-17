import os

os.environ["TOKENIZERS_PARALLELISM"] = "true"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

from torch.utils.tensorboard import SummaryWriter

import torch

torch.autograd.set_detect_anomaly(True)
from dataset import get_dataset, get_tokenizer
from transcribe_model import TranscribeModel
from torch import nn

# we should use evaluation on a validation set to see how good the model actually is 

vq_initial_loss_weight = 10
vq_warmup_steps = 1000
vq_final_loss_weight = 0.5
num_epochs = 1000
starting_steps = 0
num_examples = 100
model_id = "test1"
num_batch_repeats = 1

starting_steps = 0
BATCH_SIZE = 64
LEARNING_RATE = 0.005

def run_loss_function(log_probs, target, blank_token):
    # add log_softmax to ensure proper probability distribution

    loss_function = nn.CTCLoss(blank=blank_token)
    input_lengths = tuple(log_probs.shape[1] for _ in range(log_probs.shape[0]))
    target_lengths = (target != blank_token).sum(dim=1)
    target_lengths = tuple(t.item() for t in target_lengths)
    input_seq_first = log_probs.permute(1, 0, 2)
    loss = loss_function(input_seq_first, target, input_lengths, target_lengths)
    return loss

def main():
    log_dir = f"code/Speech-to-Text/{model_id}"
    if os.path.exists(log_dir):
        import shutil

        shutil.rmtree(log_dir)
    writer = SummaryWriter(log_dir)

    tokenizer = get_tokenizer()
    BLANK = "\u25A1"  # WHITE SQUARE (□) – safer than pasting the glyph directly
    blank_token = tokenizer.token_to_id(BLANK)
    if blank_token is None:
        raise RuntimeError(
            f"Blank token {BLANK!r} not found in tokenizer vocab. "
            "Ensure it was added as a special token during training."
        )

    # Device selection: CUDA -> MPS -> CPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")

    # Load existing model or create a new one
    model_path = f"models/{model_id}/model_latest.pth"
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    if os.path.exists(model_path):
        print(f"Loading model from {model_path}")
        model = TranscribeModel.load(model_path).to(device)
    else:
        model = TranscribeModel(
            num_codebooks=2,
            codebook_size=32,
            embedding_dim=32,
            num_transformer_layers=2,
            vocab_size=len(tokenizer.get_vocab()),
            strides=[6,6,6],
            initial_mean_pooling_kernel_size=4,
            max_seq_length=400,
        ).to(device)

    num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {num_trainable_params}")

    optimizer = torch.optim.Adam(model.parameters(), lr = LEARNING_RATE)

    dataloader = get_dataset(
        batch_size=BATCH_SIZE,
        num_examples=num_examples,
        num_workers=1,
        tokenizer=tokenizer,
    )

    ctc_losses = []
    vq_losses = []
    num_batches = len(dataloader)
    steps = starting_steps

    # num epochs is number of times you loop over the entire dataset
    for i in range(num_epochs):
        #loop over each batch
        for idx, batch in enumerate(dataloader):
            for repeat_batch in range(num_batch_repeats):
                audio = batch["audio"]
                target = batch["input_ids"]
                text = batch["text"]

                if target.shape[1] > audio.shape[1]:
                    print(
                        "Padding audio, target is longer than audio. Audio Shape: ",
                        audio.shape,
                        "Target Shape: ",
                        target.shape,
                    )
                    audio = torch.nn.functional.pad(
                        audio, (0,0,0, target.shape[1] - audio.shape[1])
                    )
                    print("After padding: ", audio.shape)

                audio = audio.to(device)
                target = target.to(device)

                optimizer.zero_grad()
                output, vq_loss = model(audio)
                ctc_loss = run_loss_function(output, target, blank_token)

                #calculate vq_loss_weight using linear warmup schedule
                vq_loss_weight = max(
                    vq_final_loss_weight,
                    vq_initial_loss_weight
                    - (vq_initial_loss_weight - vq_final_loss_weight)
                    * (steps / vq_warmup_steps),
                )
                if vq_loss is None:
                    loss = ctc_loss
                else:
                    loss = ctc_loss + vq_loss_weight * vq_loss
                if torch.isinf(loss):
                    print("Loss is inf, skipping steps", audio.shape, target.shape)
                    continue
                loss.backward()
                # Increase gradient clipping threshold
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=10.0
                ) # changed from 1.0
                optimizer.step()

                # CTC Loss = Connectionist-Temporal Classification Loss
                # This loss function designed for sequence tasks and is used when the predicted sequence and the target sequence do not match
                # lets a model learn alignments between input frames and output characters without needing fram level labels that match every input
                # frame to every input character
                # CTC does this by introducing a special blank token and considers all possible ways a target text could align with the input sequence
                # including insertions of blanks, repeated chars, etc
                # during training it uses a dynamic programming approach to compute all of the probabilities and sum those probabilities for all valid alignments which
                # is used as the final loss function that is used to train the model
                # If we had the data in an aligned formate where we knew the exact character or blank token to predict for each audio frame we could just employ
                # simple cross entropy loss to determine loss
                # However we dont, so we use CTC Loss

                ctc_losses.append(ctc_loss.item())
                if vq_loss is not None:
                    vq_losses.append(vq_loss.item())
                steps+=1

                # Log to Tensorboard every step

                if steps % 20 == 0:
                    avg_ctc_loss = sum(ctc_losses) / len(ctc_losses)
                    avg_vq_loss = sum(vq_losses) / len(vq_losses) if vq_losses else 0.0
                    avg_loss = avg_ctc_loss + vq_loss_weight * avg_vq_loss
                    print(
                        f"Num Steps: {steps}, Batch: {idx + 1}/{num_batches}, ctc_loss {avg_ctc_loss:.3f}, vq_loss: {avg_vq_loss:.3f}"
                    )

                    # Log to tensorboard
                    writer.add_scalar('Loss/CTC', avg_ctc_loss, steps)
                    writer.add_scalar('Loss/VQ', avg_vq_loss, steps)
                    writer.add_scalar('Loss/Total', avg_loss, steps)
                    writer.add_scalar('Loss/VQ_Weight', vq_loss_weight, steps)

                    ctc_losses = []
                    vq_losses = []

                # Save model every 1000 steps
                if steps % 1000 == 0:
                    model.save(model_path)
                    print(f"Model saved at step {steps}")

                # Save checkpoint every 5000 steps
                if steps % 5000 == 0:
                    checkpoint_path = f"models/{model_id}/checkpoint_{steps}.pth"
                    model.save(checkpoint_path)
                    print(f"Checkpoint saved at step {steps}")

    # Final save
    model.save(model_path)
    writer.close()
    print("Training completed!")

if __name__ == "__main__":
    main()