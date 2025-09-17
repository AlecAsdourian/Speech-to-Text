import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import datasets as hf_datasets  # huggingface 'datasets'
from datasets import load_dataset, Audio
import soundfile as sf
import io
from tokenizers import Tokenizer, models, pre_tokenizers, decoders

# ---------------------------------------------------------------------
# CommonVoiceDataset
# ---------------------------------------------------------------------
class CommonVoiceDataset(Dataset):
    def __init__(
        self,
        common_voice_dataset,
        num_examples=None,
        tokenizer=None,
    ):
        self.dataset = common_voice_dataset
        self.num_examples = (
            min(num_examples, len(common_voice_dataset))
            if num_examples is not None
            else len(common_voice_dataset)
        )
        self.tokenizer = tokenizer

    def __len__(self):
        return self.num_examples

    def __getitem__(self, idx):
        item = self.dataset[idx]

        # Handle raw audio bytes (when decode=False)
        if "bytes" in item["audio"]:
            audio_bytes = item["audio"]["bytes"]
            audio_data, sample_rate = sf.read(io.BytesIO(audio_bytes))
            waveform = torch.from_numpy(audio_data).float()
        else:
            # Fallback for normal audio array
            waveform = torch.from_numpy(item["audio"]["array"]).float()

        # Common Voice text is lower-case by default in many configs
        text = item["transcription"].upper()

        # If a Tokenizers tokenizer is provided, return input_ids too
        if self.tokenizer:
            encoded = self.tokenizer.encode(text)
            return {
                "audio": waveform,
                "text": text,
                "input_ids": encoded.ids,  # a list[int]
            }

        return {"audio": waveform, "text": text}


# ---------------------------------------------------------------------
# collate_fn
# ---------------------------------------------------------------------
def collate_fn(batch):
    # Max audio length in the batch (1-D tensors)
    max_audio_len = max(item["audio"].shape[0] for item in batch)

    # Whether we also have tokenized text (input_ids)
    has_input_ids = "input_ids" in batch[0]
    max_ids_len = 0
    if has_input_ids:
        max_ids_len = max(len(item["input_ids"]) for item in batch)

    # Pad audio sequences on the right
    audio_tensor = torch.stack(
        [
            F.pad(item["audio"], (0, max_audio_len - item["audio"].shape[0]))
            for item in batch
        ]
    )

    output_dict = {
        "audio": audio_tensor,
        "text": [item["text"] for item in batch],
    }

    # If available, pad input_ids with 0 (typical pad id)
    if has_input_ids:
        input_ids = torch.stack(
            [
                F.pad(
                    torch.tensor(item["input_ids"], dtype=torch.long),
                    (0, max_ids_len - len(item["input_ids"])),
                    value=0,  # PAD
                )
                for item in batch
            ]
        )
        output_dict["input_ids"] = input_ids

    return output_dict


# ---------------------------------------------------------------------
# get_dataset -> returns a DataLoader
# ---------------------------------------------------------------------
def get_dataset(
    batch_size: int = 32,
    num_examples: int | None = None,
    num_workers: int = 4,
    *,
    dataset_name: str = "m-aliabbas/idrak_timit_subsample1",
    split: str = "train",
    tokenizer=None,
):
    """
    Loads an HF dataset split, wraps it with CommonVoiceDataset, and returns a DataLoader.
    Pass a Tokenizers 'tokenizer' (or compatible) if you want input_ids in batches.
    """
    raw = hf_datasets.load_dataset(dataset_name, split=split)
    # Disable audio decoding to avoid FFmpeg issues
    raw = raw.cast_column("audio", Audio(decode=False))

    dataset = CommonVoiceDataset(
        raw,
        tokenizer=tokenizer,
        num_examples=num_examples,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=num_workers,
    )
    return dataloader


# ---------------------------------------------------------------------
# get_tokenizer -> returns a tokenizer for speech-to-text
# ---------------------------------------------------------------------
def get_tokenizer():
    """
    Creates a simple BPE tokenizer with alphabet characters and blank token.
    """
    tokenizer = Tokenizer(models.BPE())
    tokenizer.add_special_tokens(["□"])
    tokenizer.add_tokens(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ '"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
    tokenizer.decoder = decoders.ByteLevel()
    return tokenizer


if __name__=="__main__":
    
    tokenizer = get_tokenizer()
    dataloader = get_dataset(batch_size=32, tokenizer=tokenizer)
    for batch in dataloader:
        audio=batch["audio"]
        input_ids=batch["input_ids"]
        print(audio.shape)
        print(input_ids.shape)
        
        breakpoint()
        break