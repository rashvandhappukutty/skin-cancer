import torch
import torch.nn as nn
import torchvision.models as models

try:
    from torchvision.models import convnext_tiny, ConvNeXt_Tiny_Weights
    HAS_NEW_TORCHVISION = True
except ImportError:
    HAS_NEW_TORCHVISION = False

class HierarchicalAttentionFusion(nn.Module):
    """
    Hierarchical Attention Fusion Module for SKIN-FUSE Net.
    Fuses visual features from CNN with clinical metadata features.
    """
    def __init__(self, feature_dim, fusion_dim=512):
        super(HierarchicalAttentionFusion, self).__init__()
        # Projection layers to align dimensions
        self.vision_proj = nn.Linear(feature_dim, fusion_dim)
        self.metadata_proj = nn.Linear(feature_dim, fusion_dim)
        
        # Cross-modal Gating: Metadata gating vision and vice-versa
        self.vision_gate = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid()
        )
        self.metadata_gate = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim),
            nn.Sigmoid()
        )
        
    def forward(self, vision_features, metadata_features):
        # Flatten vision features if they are 4D (B, C, H, W)
        if len(vision_features.shape) == 4:
            vision_features = torch.flatten(vision_features, 1)
            
        # Align dimensions
        v_proj = self.vision_proj(vision_features) # (B, fusion_dim)
        m_proj = self.metadata_proj(metadata_features) # (B, fusion_dim)
        
        # Adaptive Multi-modal Gating (Hierarchical Priority)
        # We capture the gates for explainability
        v_gate_values = self.metadata_gate(m_proj)
        m_gate_values = self.vision_gate(v_proj)
        
        v_gated = v_proj * v_gate_values
        m_gated = m_proj * m_gate_values
        
        # Concatenate gated features for final classification
        fused = torch.cat([v_gated, m_gated], dim=1)
        
        return fused, (v_gate_values, m_gate_values)

class SkinFuseNet(nn.Module):
    def __init__(self, num_classes=1, metadata_dim=15, fusion_dim=512):
        super(SkinFuseNet, self).__init__()
        
        # 1. Visual Backbone: ConvNeXt-Tiny
        if HAS_NEW_TORCHVISION:
            self.backbone = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT)
        else:
            # Fallback for older torchvision
            self.backbone = models.convnext_tiny(pretrained=True)
            
        self.visual_feature_dim = self.backbone.classifier[2].in_features
        self.backbone.classifier = nn.Identity()
        
        # 2. Clinical Metadata Encoder (MLP)
        self.metadata_encoder = nn.Sequential(
            nn.Linear(metadata_dim, 128),
            nn.ReLU(),
            nn.Linear(128, self.visual_feature_dim)
        )
        
        # 3. Hierarchical Cross-Modal Attention Fusion
        self.fusion = HierarchicalAttentionFusion(self.visual_feature_dim, fusion_dim)
        
        # 4. Final Diagnostic Head
        # Note: Input dim is fusion_dim * 2 because of concatenation in HierarchicalAttentionFusion
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, image, metadata):
        # Extract visual features
        visual_features = self.backbone(image)
        
        # Encode clinical metadata
        clinical_features = self.metadata_encoder(metadata)
        
        # Hierarchical Attention Fusion
        fused_features, attention_weights = self.fusion(visual_features, clinical_features)
        
        # Classification
        logits = self.classifier(fused_features)
        return torch.sigmoid(logits), attention_weights

if __name__ == "__main__":
    # Internal validation test
    model = SkinFuseNet()
    dummy_img = torch.randn(1, 3, 224, 224)
    dummy_metadata = torch.randn(1, 15)
    prob, weights = model(dummy_img, dummy_metadata)
    print(f"Model initialized and verified. Output probability: {prob.item():.4f}")
    print(f"Attention weights range: {weights[0].min().item():.4f} to {weights[0].max().item():.4f}")
