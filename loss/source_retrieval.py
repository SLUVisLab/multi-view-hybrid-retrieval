"""Source-constrained Easy Positive retrieval with bounded negative memory."""
from collections import deque

import torch
from torch import nn

from .easy_positive import EasyPositiveLoss


class NegativeMemory:
    """Detached recent gallery descriptors; never used as positive targets."""
    def __init__(self, capacity=16384, max_age=128):
        if capacity < 0 or max_age < 1:
            raise ValueError("Invalid negative memory capacity/age")
        self.capacity, self.max_age = capacity, max_age
        self.chunks = deque()

    def _expire(self, step):
        while self.chunks and step - self.chunks[0][0] > self.max_age:
            self.chunks.popleft()

    def get(self, step, device):
        self._expire(step)
        if not self.chunks:
            return None
        self.chunks = deque((c[0], *(v.to(device) for v in c[1:])) for c in self.chunks)
        # cat returns independent storage: subsequent enqueue cannot invalidate backward.
        return tuple(torch.cat([c[i] for c in self.chunks])
                     for i in range(1, 5))

    def enqueue(self, embeddings, labels, sources, ids, step):
        if not self.capacity:
            return
        self._expire(step)
        values = (embeddings.float(), labels, sources, ids)
        self.chunks.append((step, *(v.detach()[-self.capacity:].clone() for v in values)))
        excess = sum(len(c[1]) for c in self.chunks) - self.capacity
        while excess > 0:
            chunk = self.chunks.popleft()
            remove = min(excess, len(chunk[1]))
            excess -= remove
            if remove < len(chunk[1]):
                self.chunks.appendleft((chunk[0], *(v[remove:] for v in chunk[1:])))

    def state_dict(self):
        return {"capacity": self.capacity, "max_age": self.max_age,
                "chunks": [(c[0], *(v.cpu() for v in c[1:])) for c in self.chunks]}

    def load_state_dict(self, state):
        if (state["capacity"], state["max_age"]) != (self.capacity, self.max_age):
            raise ValueError("Checkpoint negative memory configuration differs")
        self.chunks = deque(state["chunks"])


def collection_source_mean(losses, valid, collection_ids, sources, num_collections):
    """Equal weight per collection, then per available source direction."""
    totals = losses.new_zeros(num_collections).scatter_add(0, collection_ids, losses * valid)
    counts = losses.new_zeros(num_collections).scatter_add(0, collection_ids, valid.to(losses.dtype))
    means = totals / counts.clamp_min(1)
    directions = []
    for source in (0, 1):
        selected = (sources == source) & (counts > 0)
        if selected.any():
            directions.append(means[selected].mean())
    return torch.stack(directions).mean() if directions else losses.sum() * 0


class SourceRetrievalObjective(nn.Module):
    def __init__(self, mode="epshn", temperature=0.1, source_aware=True,
                 within_weight=0.25, view_weight=0.5, balanced_views=True,
                 queue_size=16384, queue_max_age=128, queue_warmup=100):
        super().__init__()
        if min(within_weight, view_weight, queue_warmup) < 0:
            raise ValueError("Loss weights/warmup must be non-negative")
        self.loss = EasyPositiveLoss(mode=mode, temperature=temperature, reduction="none")
        self.source_aware, self.within_weight = source_aware, within_weight
        self.view_weight, self.balanced_views = view_weight, balanced_views
        self.memory = NegativeMemory(queue_size, queue_max_age)
        self.queue_warmup, self.step = queue_warmup, 0

    def get_extra_state(self):
        return {"step": self.step, "memory": self.memory.state_dict()}

    def set_extra_state(self, state):
        self.step = state["step"]
        self.memory.load_state_dict(state["memory"])

    def forward(self, joint, views, labels, view_mask, query_sources,
                gallery, gallery_labels, gallery_sources, gallery_ids, query_ids):
        batch, nviews = view_mask.shape
        sources = query_sources.gather(1, view_mask.long().argmax(1)[:, None])[:, 0]
        if ((query_sources != sources[:, None]) & view_mask).any():
            raise ValueError("Each training collection must have a single query source")
        if not torch.isin(sources, sources.new_tensor([0, 1])).all() or not torch.isin(
                gallery_sources, sources.new_tensor([0, 1])).all():
            raise ValueError("Expected app/website source IDs 0/1")
        current_count = len(gallery)
        memory = self.memory.get(self.step, gallery.device) if self.step >= self.queue_warmup else None
        candidates, candidate_labels, candidate_sources, candidate_ids = gallery, gallery_labels, gallery_sources, gallery_ids
        if memory is not None:
            candidates = torch.cat((gallery, memory[0]))
            candidate_labels = torch.cat((gallery_labels, memory[1]))
            candidate_sources = torch.cat((gallery_sources, memory[2]))
            candidate_ids = torch.cat((gallery_ids, memory[3]))
        fresh = torch.arange(len(candidates), device=gallery.device) < current_count
        # Exclude every constituent asset, including stale copies in negative memory.
        overlap = ((query_ids[:, :, None] == candidate_ids[None, None, :]) &
                   view_mask[:, :, None]).any(1)
        same_hotel = labels[:, None] == candidate_labels[None, :]
        opposite = sources[:, None] != candidate_sources[None, :]
        cross_positive = same_hotel & opposite & fresh & ~overlap
        has_cross = cross_positive.any(1)
        if self.source_aware:
            # Without an opposite-source positive, use a separate within-source episode.
            destination = torch.where(has_cross, 1 - sources, sources)
            domain_mask = candidate_sources[None, :] == destination[:, None]
        else:
            domain_mask = torch.ones_like(same_hotel)
        positive_mask = domain_mask & fresh & ~overlap
        negative_mask = domain_mask & ~overlap
        # EasyPositiveLoss also excludes same-hotel memory from negative candidates.
        joint_losses, joint_info = self.loss(joint, candidates, labels, candidate_labels,
                                             positive_mask, negative_mask, return_details=True)
        episode_ids = torch.arange(batch, device=gallery.device)
        view_episode_ids = episode_ids[:, None].expand(-1, nviews)[view_mask]
        view_losses, view_info = self.loss(views[view_mask], candidates, labels[view_episode_ids],
                                          candidate_labels, positive_mask[view_episode_ids],
                                          negative_mask[view_episode_ids], return_details=True)

        def reduce(losses, valid, ids, balance):
            if not self.source_aware:
                if balance:
                    result = collection_source_mean(losses, valid, ids, sources, batch)
                else:
                    result = losses[valid].mean() if valid.any() else losses.sum() * 0
                return result, {"unrestricted": result}
            result = losses.sum() * 0
            components = {}
            for name, selected, weight in (("cross", has_cross, 1.0), ("within", ~has_cross, self.within_weight)):
                mask = valid & selected[ids]
                components[name] = collection_source_mean(losses, mask, ids, sources, batch)
                result = result + weight * components[name]
            return result, components

        joint_loss, joint_components = reduce(joint_losses, joint_info["valid_query_mask"], episode_ids, True)
        view_loss, view_components = reduce(view_losses, view_info["valid_query_mask"], view_episode_ids, self.balanced_views)
        total = joint_loss + self.view_weight * view_loss
        selected_positive = joint_info["positive_index"]
        valid = joint_info["valid_query_mask"]
        stats = {"total": total.detach(), "joint": joint_loss.detach(), "view": view_loss.detach(),
                 "positive_candidates_mean": (same_hotel & positive_mask).sum(1).float().mean(),
                 "cross_positive_candidates_mean": cross_positive.sum(1).float().mean(),
                 "cross_available_fraction": has_cross.float().mean(),
                 "cross_selected_fraction": ((candidate_sources[selected_positive] != sources) & valid).sum()
                                            / valid.sum().clamp_min(1),
                 "valid_fraction": valid.float().mean(),
                 "negative_memory_images": len(candidates) - current_count,
                 "negative_memory_fill_fraction": (len(candidates) - current_count) / max(1, self.memory.capacity),
                 "negative_memory_oldest_age": self.step - self.memory.chunks[0][0] if memory is not None else 0,
                 "semi_hard_fraction": (joint_info["has_semi_hard"] & valid).sum() / valid.sum().clamp_min(1)}
        for branch, components, info, ids in (("joint", joint_components, joint_info, episode_ids),
                                               ("view", view_components, view_info, view_episode_ids)):
            stats.update({f"{branch}_{name}_loss": value.detach() for name, value in components.items()})
            valid_branch = info["valid_query_mask"]
            if valid_branch.any():
                positive = info["positive_similarity"][valid_branch]
                negative = info["negative_similarity"][valid_branch]
                stats[f"{branch}_positive_cosine"] = positive.mean()
                stats[f"{branch}_mined_negative_cosine"] = negative.mean()
                stats[f"{branch}_mined_margin"] = (positive - negative).mean()
                stats[f"{branch}_hard_negative_cosine"] = info["hard_negative_similarity"][valid_branch].mean()
                stats[f"{branch}_hard_margin"] = (positive - info["hard_negative_similarity"][valid_branch]).mean()
                stats[f"{branch}_candidate_r1"] = collection_source_mean(
                    info["candidate_top1_correct"].float(), valid_branch, ids, sources, batch)
        for source, name in ((0, "app_to_web"), (1, "web_to_app")):
            selected = valid & has_cross & (sources == source)
            if self.source_aware and selected.any():
                stats[f"{name}_candidate_r1"] = joint_info["candidate_top1_correct"][selected].float().mean()
        if self.training:
            self.memory.enqueue(gallery, gallery_labels, gallery_sources, gallery_ids, self.step)
            self.step += 1
        return total, stats
