"""Token-context TCN with one BIO prediction per original Unicode code point."""
import re
import unicodedata

import torch
from torch import nn

UNICODE_GROUPS = "LMNPSZC"
TOKENS = re.compile(r"\w+|\s+|[^\w\s]", flags=re.UNICODE)


def collate(texts):
    """Keep whitespace and punctuation as tokens, without normalizing offsets."""
    length = max(1, max(map(len, texts)))
    chars = torch.zeros((len(texts), length), dtype=torch.long)
    features = torch.zeros((len(texts), length, 10))
    token_ids = torch.zeros_like(chars)
    token_count = 1
    for i, text in enumerate(texts):
        if text:
            chars[i, :len(text)] = torch.tensor([1 + ord(char) % 8191 for char in text])
            groups = torch.tensor([UNICODE_GROUPS.index(unicodedata.category(char)[0]) for char in text])
            features[i, :len(text), :7].scatter_(1, groups.unsqueeze(1), 1)
            features[i, :len(text), 7:] = torch.tensor([
                (char.isupper(), char.islower(), char.isspace()) for char in text
            ])
        for token, match in enumerate(TOKENS.finditer(text)):
            token_ids[i, match.start():match.end()] = token
            token_count = max(token_count, token + 1)
    return chars, features, token_ids, token_count


class TCN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embedding = nn.Embedding(8192, 32, padding_idx=0)
        self.rule_projection = None
        self.local = nn.Conv1d(42, 48, 3, padding=1)
        self.local_refine = nn.Conv1d(48, 48, 5, padding=2)
        self.token_projection = nn.Linear(48, width)
        self.depthwise = nn.ModuleList([
            nn.Conv1d(width, width, 3, padding=d, dilation=d, groups=width)
            for d in (1, 2, 4, 8, 16)
        ])
        self.pointwise = nn.ModuleList([nn.Linear(width, width) for _ in self.depthwise])
        self.head = nn.Sequential(nn.Linear(48 + width, 64), nn.GELU(), nn.Linear(64, 31))

    def enable_rule_hints(self, channels):
        self.rule_projection = nn.Conv1d(channels, 48, 1, bias=False)
        nn.init.zeros_(self.rule_projection.weight)

    def forward(self, chars, features, token_ids, token_count, hints=None):
        valid = chars.ne(0)
        char_mask = valid.unsqueeze(1)
        char_input = torch.cat((self.embedding(chars), features), dim=-1).transpose(1, 2)
        local = self.local(char_input)
        if hints is not None and self.rule_projection is not None:
            local = local + self.rule_projection(hints.transpose(1, 2))
        local = nn.functional.gelu(local) * char_mask
        local = (nn.functional.gelu(self.local_refine(local)) * char_mask).transpose(1, 2)
        token_mask = torch.zeros((chars.shape[0], token_count), dtype=torch.long, device=chars.device)
        token_mask.scatter_add_(1, token_ids, valid.long())
        token_mask = token_mask.ne(0).unsqueeze(-1)
        pool_indices = token_ids.unsqueeze(-1).expand_as(local)
        pooled = local.new_full((chars.shape[0], token_count, local.shape[-1]), -torch.inf)
        pooled = pooled.scatter_reduce(
            1, pool_indices, local.masked_fill(~valid.unsqueeze(-1), -torch.inf),
            reduce="amax", include_self=True,
        )
        context = self.token_projection(pooled.masked_fill(~token_mask, 0)) * token_mask
        for depthwise, pointwise in zip(self.depthwise, self.pointwise, strict=True):
            hidden = nn.functional.gelu(depthwise(context.transpose(1, 2))).transpose(1, 2)
            context = (context + pointwise(hidden)) * token_mask
        char_context = context.gather(1, token_ids.unsqueeze(-1).expand(-1, -1, context.shape[-1]))
        return self.head(torch.cat((local, char_context), dim=-1))


def spans(tags):
    found = set()
    start, active = 0, None
    for end, tag in enumerate([*tags, 0]):
        label = (tag - 1) // 2 if tag else None
        if tag and tag % 2 == 0 and label == active:
            continue
        if active is not None:
            found.add((start, end, active))
        start, active = end, label
    return found
