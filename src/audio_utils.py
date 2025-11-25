import librosa
import numpy as np

def load_wav(path, sr=22050):
    wav, _ = librosa.load(path, sr=sr, mono=True)
    return wav

def trim_silence(wav, top_db=20):
    intervals = librosa.effects.split(wav, top_db=top_db)
    if len(intervals) == 0:
        return wav
    return np.concatenate([wav[s:e] for s,e in intervals])

def wav_to_log_mel(wav, sr=22050, n_mels=128, n_fft=2048, hop_length=512):
    S = librosa.feature.melspectrogram(y=wav, sr=sr, n_fft=n_fft,
                                       hop_length=hop_length, n_mels=n_mels)
    S_db = librosa.power_to_db(S, ref=np.max)
    return S_db

# simple augmentation
def add_noise(wav, noise_level=0.005):
    noise = np.random.randn(len(wav))
    augmented = wav + noise_level * noise
    return augmented
