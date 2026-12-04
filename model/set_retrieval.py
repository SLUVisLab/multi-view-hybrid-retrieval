"""Shared image encoding followed by permutation-invariant collection fusion."""
import timm
import torch
from torch import nn
from torch.nn import functional as F


class SetRetrievalModel(nn.Module):
    def __init__(self, architecture="vit_base_patch16_dinov3.lvd1689m",
                 embedding_dim=512, max_views=4, image_size=224,
                 fusion="attention", spatial_grid=2, fusion_depth=2,
                 fusion_heads=8, pretrained=True, pretrained_path=None,
                 backbone=None):
        super().__init__()
        if fusion not in {"mean", "attention"}:
            raise ValueError("fusion must be mean or attention")
        if min(embedding_dim, max_views, fusion_depth, fusion_heads) < 1 or spatial_grid < 0:
            raise ValueError("Invalid model dimensions")
        if embedding_dim % fusion_heads:
            raise ValueError("embedding_dim must be divisible by fusion_heads")
        options = {}
        if pretrained_path:
            # timm's pretrained loader applies the architecture's checkpoint filter.
            options["pretrained_cfg_overlay"] = {"file": str(pretrained_path)}
        self.backbone = backbone if backbone is not None else timm.create_model(
            architecture, pretrained=pretrained or bool(pretrained_path),
            num_classes=0, img_size=image_size, **options)
        self.embed_dim = embedding_dim
        self.n = max_views
        self.fusion = fusion
        self.spatial_grid = spatial_grid
        self.backbone_frozen = False
        width = self.backbone.num_features
        self.projection = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, embedding_dim))
        if fusion == "attention":
            self.token_projection = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, embedding_dim))
            # Region identity is shared across photographs; there are no view-slot IDs.
            self.region_embedding = nn.Parameter(torch.zeros(1, 1 + spatial_grid**2, embedding_dim))
            self.collection_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
            layer = nn.TransformerEncoderLayer(embedding_dim, fusion_heads,
                                               dim_feedforward=embedding_dim * 2,
                                               dropout=0, activation="gelu",
                                               batch_first=True, norm_first=True)
            self.set_encoder = nn.TransformerEncoder(layer, fusion_depth,
                                                     enable_nested_tensor=False)
            self.fusion_projection = nn.Sequential(nn.LayerNorm(embedding_dim),
                                                   nn.Linear(embedding_dim, embedding_dim))
            # Start close to the strong, interpretable mean-pooling baseline.
            nn.init.normal_(self.collection_token, std=0.02)
            nn.init.normal_(self.region_embedding, std=0.02)
            nn.init.normal_(self.fusion_projection[-1].weight, std=1e-3)
            nn.init.zeros_(self.fusion_projection[-1].bias)

    def freeze_backbone(self, frozen=True):
        self.backbone_frozen = frozen
        self.backbone.requires_grad_(not frozen)
        self.backbone.train(self.training and not frozen)

    def train(self, mode=True):
        super().train(mode)
        if self.backbone_frozen:
            self.backbone.eval()
        return self

    def _features(self, images, spatial):
        features = self.backbone.forward_features(images)
        if not torch.is_tensor(features) or features.ndim != 3:
            raise ValueError("The shared encoder must expose [images, tokens, channels] features")
        global_features = self.backbone.forward_head(features, pre_logits=True)
        regions = global_features[:, None]
        if spatial and self.spatial_grid:
            prefix = getattr(self.backbone, "num_prefix_tokens", 1)
            patches = features[:, prefix:]
            grid = self.backbone.patch_embed.grid_size
            if patches.shape[1] != grid[0] * grid[1]:
                raise ValueError("Unexpected patch grid; register/prefix tokens must be excluded")
            patches = patches.transpose(1, 2).reshape(len(images), -1, *grid)
            pooled = F.adaptive_avg_pool2d(patches, self.spatial_grid).flatten(2).transpose(1, 2)
            regions = torch.cat((regions, pooled), dim=1)
        return global_features, regions

    def forward(self, images, view_mask=None, return_embeddings=True,
                return_logits=False, return_collection=True):
        if return_logits or not return_embeddings:
            raise ValueError("SetRetrievalModel exposes embeddings only; disable classification loss")
        if images.ndim != 5 or not 1 <= images.shape[1] <= self.n:
            raise ValueError("Expected [B,V,3,H,W] images within max_views")
        batch, views = images.shape[:2]
        mask = (torch.ones(batch, views, device=images.device, dtype=torch.bool)
                if view_mask is None else view_mask.to(images.device, dtype=torch.bool))
        if mask.shape != (batch, views) or not mask.any(1).all():
            raise ValueError("Each collection needs at least one valid view")
        use_attention = return_collection and self.fusion == "attention"
        # Padding never enters the expensive encoder (or its normalization layers).
        features, regions = self._features(images[mask], use_attention)
        valid = F.normalize(self.projection(features).float(), dim=-1)
        individual = valid.new_zeros(batch, views, self.embed_dim)
        individual[mask] = valid
        output = {"single": {"embeddings": individual.reshape(-1, self.embed_dim),
                             "valid_mask": mask.reshape(-1)}}
        if return_collection:
            count = mask.sum(1, keepdim=True)
            mean = individual.sum(1) / count
            joint = F.normalize(mean, dim=-1)
            if use_attention:
                tokens = self.token_projection(regions) + self.region_embedding
                padded = tokens.new_zeros(batch, views, tokens.shape[1], self.embed_dim)
                padded[mask] = tokens
                packed = padded.flatten(1, 2)
                token_mask = mask[:, :, None].expand(-1, -1, tokens.shape[1]).flatten(1)
                sequence = torch.cat((self.collection_token.expand(batch, -1, -1), packed), dim=1)
                padding = torch.cat((torch.zeros(batch, 1, device=mask.device, dtype=torch.bool),
                                     ~token_mask), dim=1)
                fused = self.set_encoder(sequence, src_key_padding_mask=padding)[:, 0]
                learned = F.normalize(mean + self.fusion_projection(fused).float(), dim=-1)
                # A singleton has exactly its gallery/single-image representation.
                joint = torch.where(count == 1, joint, learned)
            output["mv_collection"] = {"embeddings": joint, "num_views": count[:, 0]}
        return output

    def forward_embeddings(self, images, view_mask=None, return_collection=True):
        return self(images, view_mask=view_mask, return_collection=return_collection)
