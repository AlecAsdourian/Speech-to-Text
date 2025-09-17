from datasets import load_dataset, Audio
import soundfile as sf
import io
from tokenizers import Tokenizer, models, pre_tokenizers, decoders
import dataset

# Load dataset 
ds = load_dataset("m-aliabbas/idrak_timit_subsample1", split="train")

print("Dataset features:", ds.features)
print("Dataset length:", len(ds))

# Disable audio decoding to get raw bytes
ds_no_decode = ds.cast_column("audio", Audio(decode=False))
sample = ds_no_decode[0]

print("Sample keys:", sample.keys())
print("Transcript:", sample["transcription"])

# Decode audio from raw bytes
audio_bytes = sample["audio"]["bytes"]
audio_data, sample_rate = sf.read(io.BytesIO(audio_bytes))

print(f"Audio shape: {audio_data.shape}")
print(f"Sample rate: {sample_rate}")
print(f"Audio length: {len(audio_data) / sample_rate:.2f} seconds")


def get_tokenizer(save_path="tokenizer.json"):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.add_special_tokens(["□"])  # Pass as list, not string
    tokenizer.add_tokens(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ '"))
    
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()
    tokenizer.decoder = decoders.ByteLevel()
    # Note: blank_token is not a standard tokenizer attribute
    tokenizer.save(save_path)
    return tokenizer
    
    
tokenizer = get_tokenizer()
# each character in alphabet has an integer value
print(sorted(tokenizer.get_vocab().items(), key=lambda x:x[1]))

# this tokenizes our input text or the transcription of the first audio in the data set "don t ask me to carry an oily rag like that"
transcript = sample["transcription"].upper()
input_ids = tokenizer.encode(transcript)
print(input_ids.ids)

transcript = "avb's"
transcript = transcript.upper()
input_ids = tokenizer.encode(transcript)
print(input_ids.ids)

if __name__=="__main__":
    dataloader = dataset.get_dataset(batch_size=32)
    for batch in dataloader:
        audio=batch["audio"]
        input_ids=batch["input_ids"]
        print(audio.shape)
        print(input_ids.shape)
        
        breakpoint()
        break