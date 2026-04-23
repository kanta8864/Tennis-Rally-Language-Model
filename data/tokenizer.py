from typing import List


class TennisRallyTokenizer:
    # Special tokens
    PAD_TOKEN = "<pad>"
    UNK_TOKEN = "<unk>"
    BOS_TOKEN = "<bos>"  # Beginning of sequence
    EOS_TOKEN = "<eos>"  # End of sequence
    MASK_TOKEN = "<mask>"

    # Basic code categories
    SERVE_DIRECTIONS = {"4", "5", "6"}  # wide, body, down T
    SHOT_TYPES = {
        "f",  # forehand groundstroke
        "b",  # backhand groundstroke
        "r",  # forehand slice
        "s",  # backhand slice
        "v",  # forehand volley
        "z",  # backhand volley
        "o",  # standard overhead/smash
        "p",  # backhand overhead/smash
        "u",  # forehand drop shot
        "y",  # backhand drop shot
        "l",  # forehand lob
        "m",  # backhand lob
        "h",  # forehand half-volley
        "i",  # backhand half-volley
        "j",  # forehand swinging volley
        "k",  # backhand swinging volley
        "t",  # trick shot (behind-the-back, between-the-legs, tweeners)
        "q",  # unknown shot
    }
    DIRECTIONS = {"1", "2", "3", "0"}  # forehand side, middle, backhand side, unknown
    DEPTHS = {"7", "8", "9"}  # shallow, moderate, deep
    POSITIONS = {"+", "-", "="}  # approach, net, baseline
    POINT_ENDINGS = {"*", "@", "#"}  # winner, unforced error, forced error
    ERROR_TYPES = {
        "n",
        "w",
        "d",
        "x",
        "g",
        "q",
    }  # net, wide, deep, wide+deep, foot fault, unknown

    def __init__(self, max_seq_length=128):
        self.max_seq_length = max_seq_length
        self.vocab = self._build_vocab()
        self.token_to_id = {token: i for i, token in enumerate(self.vocab)}
        self.id_to_token = {i: token for i, token in enumerate(self.vocab)}

    def _build_vocab(self) -> List[str]:
        """Build vocabulary of all possible tokens."""
        vocab = [
            self.PAD_TOKEN,
            self.UNK_TOKEN,
            self.BOS_TOKEN,
            self.EOS_TOKEN,
            self.MASK_TOKEN,
        ]

        # Serve direction tokens (can be plain or serve and volley)
        for direction in self.SERVE_DIRECTIONS:
            vocab.append(direction)
            vocab.append(direction + "+")

        # Rally shot tokens: shot + optional position + optional direction
        for shot in self.SHOT_TYPES:
            vocab.append(shot)  # shot alone
            for direction in self.DIRECTIONS:
                vocab.append(shot + direction)  # shot + direction
            for position in self.POSITIONS:
                vocab.append(shot + position)  # shot + position
                for direction in self.DIRECTIONS:
                    vocab.append(
                        shot + position + direction
                    )  # shot + position + direction

        # Return shot tokens: shot + direction + depth (depth is a suffix for returns only)
        for shot in self.SHOT_TYPES:
            for depth in self.DEPTHS:
                vocab.append(shot + depth)  # return: shot + depth (no direction)
            for direction in self.DIRECTIONS:
                for depth in self.DEPTHS:
                    vocab.append(
                        shot + direction + depth
                    )  # return: shot + direction + depth

        # Add point endings
        vocab.extend(self.POINT_ENDINGS)

        # Add error type combinations
        for ending in ["@", "#"]:
            vocab.append(ending)
            for error_type in self.ERROR_TYPES:
                vocab.append(error_type + ending)

        # Add winner combinations
        vocab.append("*")
        for direction in self.DIRECTIONS:
            vocab.append("*" + direction)

        return vocab

    def _parse_rally_sequence(self, sequence: str) -> List[str]:
        """
        Parse a rally sequence into individual tokens.

        Uses regex to identify patterns in the sequence.
        """
        if not sequence or sequence.isspace():
            return []

        tokens = []
        i = 0

        while i < len(sequence):
            char = sequence[i]

            # Try to match longer patterns first, in order of complexity
            matched = False

            # Server and volley pattern (2 chars): e.g. '4+', '5+', '6+'
            if not matched and i + 1 < len(sequence):
                pattern = sequence[i : i + 2]
                if pattern[0] in self.SERVE_DIRECTIONS and pattern[1] == "+":
                    tokens.append(pattern)
                    i += 2
                    matched = True

            # Serve direction alone (1 char): e.g. '4'
            if not matched and char in self.SERVE_DIRECTIONS:
                tokens.append(char)
                i += 1
                matched = True

            # Shot + position + direction (3 chars): e.g. 'f+3', 'b-1'
            if not matched and i + 2 < len(sequence):
                pattern = sequence[i : i + 3]
                if (
                    pattern[0] in self.SHOT_TYPES
                    and pattern[1] in self.POSITIONS
                    and pattern[2] in self.DIRECTIONS
                ):
                    tokens.append(pattern)
                    i += 3
                    matched = True

            # Shot + direction + depth (3 chars): e.g. 'f39', 's28' (return shots)
            if not matched and i + 2 < len(sequence):
                pattern = sequence[i : i + 3]
                if (
                    pattern[0] in self.SHOT_TYPES
                    and pattern[1] in self.DIRECTIONS
                    and pattern[2] in self.DEPTHS
                ):
                    tokens.append(pattern)
                    i += 3
                    matched = True

            # Shot + direction (2 chars): e.g. 'f3', 'b1'
            if not matched and i + 1 < len(sequence):
                pattern = sequence[i : i + 2]
                if pattern[0] in self.SHOT_TYPES and pattern[1] in self.DIRECTIONS:
                    tokens.append(pattern)
                    i += 2
                    matched = True

            # Shot + position (2 chars): e.g. 'f+', 'b-'
            if not matched and i + 1 < len(sequence):
                pattern = sequence[i : i + 2]
                if pattern[0] in self.SHOT_TYPES and pattern[1] in self.POSITIONS:
                    tokens.append(pattern)
                    i += 2
                    matched = True

            # Shot + depth (2 chars): e.g. 'f9' (return with depth, no direction)
            if not matched and i + 1 < len(sequence):
                pattern = sequence[i : i + 2]
                if pattern[0] in self.SHOT_TYPES and pattern[1] in self.DEPTHS:
                    tokens.append(pattern)
                    i += 2
                    matched = True

            # Error type + ending (2 chars): e.g. 'n@', 'w#'
            if not matched and i + 1 < len(sequence):
                pattern = sequence[i : i + 2]
                if pattern[0] in self.ERROR_TYPES and pattern[1] in self.POINT_ENDINGS:
                    tokens.append(pattern)
                    i += 2
                    matched = True

            # Winner + direction (2 chars): e.g. '*3'
            if not matched and i + 1 < len(sequence):
                pattern = sequence[i : i + 2]
                if pattern[0] == "*" and pattern[1] in self.DIRECTIONS:
                    tokens.append(pattern)
                    i += 2
                    matched = True

            # Single character fallback: point endings and lone shot types
            if not matched:
                if char in self.POINT_ENDINGS | self.SHOT_TYPES:
                    tokens.append(char)
                    i += 1
                else:
                    # Skip truly unknown characters (e.g. '^', '!')
                    i += 1

        return tokens

    def encode(self, sequence: str, add_special_tokens: bool = True) -> List[int]:
        """
        Encode a rally sequence into token IDs.

        Args:
            sequence: Raw rally sequence string
            add_special_tokens: Whether to add BOS/EOS tokens

        Returns:
            List of token IDs
        """
        tokens = self._parse_rally_sequence(sequence)

        if add_special_tokens:
            tokens = [self.BOS_TOKEN] + tokens + [self.EOS_TOKEN]

        # Convert to IDs, using UNK for unknown tokens
        token_ids = []
        for token in tokens:
            token_id = self.token_to_id.get(token, self.token_to_id[self.UNK_TOKEN])
            token_ids.append(token_id)

        # Truncate if too long
        if len(token_ids) > self.max_seq_length:
            if add_special_tokens:
                token_ids = token_ids[: self.max_seq_length - 1] + [
                    self.token_to_id[self.EOS_TOKEN]
                ]
            else:
                token_ids = token_ids[: self.max_seq_length]

        return token_ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        """
        Decode token IDs back to rally sequence string.

        Args:
            token_ids: List of token IDs
            skip_special_tokens: Whether to exclude BOS/EOS/PAD tokens

        Returns:
            Rally sequence string
        """
        tokens = []
        for token_id in token_ids:
            token = self.id_to_token.get(token_id, self.UNK_TOKEN)
            if skip_special_tokens and token in [
                self.BOS_TOKEN,
                self.EOS_TOKEN,
                self.PAD_TOKEN,
            ]:
                continue
            tokens.append(token)

        return "".join(tokens)

    def get_vocab_size(self) -> int:
        """Get the size of the vocabulary."""
        return len(self.vocab)


if __name__ == "__main__":
    tokenizer = TennisRallyTokenizer()
