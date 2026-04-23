# Tennis Match Charting Notation System

This document explains the notation system used in the Tennis Match Charting Project for encoding tennis rallies.

## Basic Structure

Each rally is encoded as a sequence of codes representing:

1. **Serve** (direction + type)
2. **Return** (depth + type + direction)
3. **Subsequent shots** (position + type + direction)
4. **Point ending** (error type or winner)

## Code Categories

### Serve Direction

- `4` = Wide (out wide)
- `5` = Body (to the body)
- `6` = Down the T (down the middle)

### Shot Types

- `f` = Forehand
- `b` = Backhand
- `s` = Backhand slice
- `r` = Forehand slice/chip
- `v` = Volley
- `z` = Smash/overhead
- `o` = Overhead/smash
- `l` = Lob
- `m` = Monfils (unusual shot)
- `h` = Half-volley
- `t` = Trick shot/dropshot
- `p` = Passing shot
- `u` = Unknown/unusual

### Shot Direction (after serve)

- `1` = To right-hander's forehand (or lefty's backhand)
- `2` = Down the middle
- `3` = To right-hander's backhand (or lefty's forehand)

### Return Depth (for returns only)

- `7` = Shallow (in service boxes)
- `8` = Moderate depth (behind service line but not deep)
- `9` = Very deep (back quarter of court)

### Court Position

- `+` = Approach shot (moving forward to net)
- `-` = At net
- `=` = At baseline (unusual for volleys/smashes)

### Point Ending

- `*` = Winner
- `@` = Unforced error
- `#` = Forced error

### Error Types (appended to error symbol)

- `n` = Net
- `w` = Wide
- `d` = Deep
- `x` = Wide and deep

## Examples

### Simple Rally

`4f39f3f3d@`

- `4` = Serve out wide
- `f3` = Forehand return to backhand side
- `9` = Very deep return
- `f3` = Forehand crosscourt
- `f3` = Forehand crosscourt
- `d@` = Deep unforced error

### Complex Rally

`6svlon@`

- `6` = Serve down the T
- `s` = Slice return
- `v` = Volley
- `l` = Lob
- `o` = Overhead
- `n@` = Net unforced error

### Serve and Volley

`4+s28v1f-3*`

- `4+` = Wide serve with approach (serve & volley)
- `s28` = Moderate depth slice return down middle
- `v1` = Volley to forehand side
- `f-3` = Forehand from net to backhand side
- `*` = Winner

## Special Cases

- Second serves are in the `2nd` column if the first serve was a fault
- `6*` = Ace
- `4*` = Service winner
- Double faults are marked in notes or have special handling

## Tokenization Strategy

For the language model, we need to:

1. Split sequences into individual meaningful tokens
2. Handle the hierarchical nature (serve vs. rally shots)
3. Preserve the sequential structure
4. Create special tokens for point endings

### Proposed Tokenization

- Keep serve direction as single token: `4`, `5`, `6`
- Split return into components: depth + type + direction
- Split rally shots into: position + type + direction
- Keep error endings as single tokens: `*@`, `#@`, `n@`, `w@`, etc.</content>
  <parameter name="filePath">/Users/kantatanahashi/Documents/projects/Rally-Language-Model/tennis_notation_guide.md
