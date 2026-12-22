import random
import hashlib
from pathlib import Path
from collections import deque
import torch
import torch.nn as nn
import torch.nn.functional as F

class DriveSystem:
    """Drive system - UNCHANGED (personality preserved)."""
    def __init__(self, personality_bias: str = "balanced"):
        self.curiosity = 0.5
        self.social = 0.5
        self.boredom = 0.0
        self.knowledge = 0.5
        
        self.personality_bias = personality_bias
        # LARGE SCALE NOISE LEVELS: higher to compensate for larger network
        if personality_bias == "explorer":
            self.curiosity = 0.8
            self.noise_level = 0.6      # was 0.5
        elif personality_bias == "socialite":
            self.social = 0.8
            self.noise_level = 0.25     # was 0.2
        elif personality_bias == "sage":
            self.knowledge = 0.8
            self.noise_level = 0.35     # was 0.3
        else:
            self.noise_level = 0.4      # was 0.35
        
    def update(self, novelty: float = 0.0, interaction: float = 0.0, repetition: float = 0.0):
        self.curiosity = min(1.0, self.curiosity + 0.05)
        self.curiosity = max(0, self.curiosity - novelty * 0.3)
        self.social = min(1.0, self.social + 0.03)
        self.social = max(0, self.social - interaction * 0.4)
        self.boredom = min(1.0, self.boredom + repetition * 0.3)
        self.boredom = max(0, self.boredom - novelty * 0.2)
        self.knowledge = min(1.0, self.knowledge + novelty * 0.05)
        self.knowledge = max(0, self.knowledge - 0.1)
    
    def get_dominant_drive(self) -> str:
        drives = {"curiosity": self.curiosity, "social": self.social, 
                  "boredom": self.boredom, "knowledge": self.knowledge}
        return max(drives, key=drives.get)
    
    def get_state(self) -> dict:
        return {
            "curiosity": round(self.curiosity, 3),
            "social": round(self.social, 3),
            "boredom": round(self.boredom, 3),
            "knowledge": round(self.knowledge, 3)
        }

class DriveBioBrain(nn.Module):
    """BioBrain with drives - LARGE SCALE with personality preserved."""
    def __init__(self, brain_id: str, input_size: int = 256, hidden_size: int = 512, output_size: int = 256):
        super().__init__()
        self.brain_id = brain_id
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        from bio_brain import GrowingSparseSNNLayer, LIFNeuron, K_WTA_HIDDEN, K_WTA_OUTPUT, MAX_FAN_OUT
        
        self.w1 = GrowingSparseSNNLayer(input_size, hidden_size, max_fan_out=MAX_FAN_OUT)
        self.w2 = GrowingSparseSNNLayer(hidden_size, output_size, max_fan_out=MAX_FAN_OUT)
        self.hidden_layer = LIFNeuron(hidden_size)
        self.output_layer = LIFNeuron(output_size)
        
        self.drives = DriveSystem()
        self.recent_outputs = deque(maxlen=10)
        self.vocab = {}
        
    def process_with_drives(self, stimulus: torch.Tensor, context: deque, vocab: dict, noise_level: float = None):
        from bio_brain import k_wta, stimulus_to_word, context_to_stimulus, K_WTA_HIDDEN, K_WTA_OUTPUT, K_WTA_INPUT
        
        if noise_level is None:
            noise_level = self.drives.noise_level
        
        ctx_stimulus = context_to_stimulus(context, vocab)
        combined = stimulus + ctx_stimulus
        combined = k_wta(combined, k=K_WTA_INPUT)
        
        self.hidden_layer.reset_state()
        h_spikes_acc = torch.zeros(self.hidden_size)
        for _ in range(20):
            h_current = self.w1(combined)
            h_spike = self.hidden_layer(h_current)
            h_spikes_acc += h_spike
        
        # LARGE SCALE NOISE: Applied to larger hidden layer
        if noise_level > 0:
            h_spikes_acc = h_spikes_acc + torch.randn_like(h_spikes_acc) * noise_level
        
        # LARGE SCALE k-WTA: 60/512 = same 12% sparsity
        h_rate = k_wta(h_spikes_acc, k=K_WTA_HIDDEN)
        o_activity = torch.relu(self.w2(h_rate))
        o_rate = k_wta(o_activity, k=K_WTA_OUTPUT)
        
        output_word = stimulus_to_word(o_rate, vocab)
        
        novelty = 1.0 if output_word not in self.recent_outputs else 0.0
        if len(self.recent_outputs) >= 2:
            recent_list = list(self.recent_outputs)
            unique_ratio = len(set(recent_list[-5:])) / min(5, len(recent_list))
            repetition = 1.0 - unique_ratio
        else:
            repetition = 0.0
        
        self.drives.update(novelty=novelty, repetition=repetition)
        self.recent_outputs.append(output_word)
        
        return output_word, o_rate
    
    def get_personality_profile(self) -> str:
        dominant = self.drives.get_dominant_drive()
        if dominant == "curiosity": return "Explorer (curious, seeking novelty)"
        elif dominant == "social": return "Socialite (seeking interaction)"
        elif dominant == "boredom": return "Restless (bored, needs stimulation)"
        elif dominant == "knowledge": return "Sage (seeking knowledge)"
        else: return "Balanced"