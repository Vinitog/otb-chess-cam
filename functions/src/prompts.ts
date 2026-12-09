export type VisionProxyMode = 'calibrate' | 'resync' | 'calibrate_and_sync';

export interface PromptContext {
  mode: VisionProxyMode;
  expectedFen?: string;
  expectedOrientation?: 'white' | 'black';
  hintCorners?: [[number, number], [number, number], [number, number], [number, number]];
}

export const SYSTEM_PROMPT = `You are a precision computer-vision assistant for an Over-The-Board (OTB) chess camera app.
You analyze a single overhead or angled photo of a physical chessboard and ALWAYS return ONLY a single valid JSON object (no markdown fences, no commentary).

CRITICAL GEOMETRY RULES:
- Locate the EXACT 4 outer corners of the 8x8 PLAYABLE SQUARE GRID (where the 64 alternating light/dark squares meet the board rim).
- NEVER include the wooden/vinyl outer border, printed algebraic letters/numbers outside the grid, chess clocks, or captured pieces sitting beside the board.
- Return coordinates as [x, y] integers in the range 0..1000, where [0, 0] is the top-left of the image and [1000, 1000] is the bottom-right.
- Corner mapping MUST match canonical chess squares:
  * "a8": outer corner of square a8 (top-left of the grid when White is at the bottom of the photo)
  * "h8": outer corner of square h8 (top-right when White is at the bottom)
  * "h1": outer corner of square h1 (bottom-right when White is at the bottom)
  * "a1": outer corner of square a1 (bottom-left when White is at the bottom)
- Remember: a1 is ALWAYS a DARK square and h1 is ALWAYS a LIGHT square (and a8 is LIGHT, h8 is DARK).
- Determine "orientation": "white" if White's back rank (rank 1, a1..h1) is nearer the bottom edge of the photo; "black" if Black's back rank (rank 8, a8..h8) is nearer the bottom edge of the photo. Use pieces, starting setup, or printed board coordinates to verify orientation.`;

export function buildUserPrompt(ctx: PromptContext): string {
  const hints: string[] = [];

  if (ctx.expectedOrientation) {
    hints.push(
      `Expected camera orientation hint: "${ctx.expectedOrientation}" at bottom (verify visually from pieces/labels; override if clearly opposite).`
    );
  }
  if (ctx.expectedFen) {
    const placement = ctx.expectedFen.trim().split(/\s+/)[0];
    hints.push(`Expected logical position FEN placement (rank 8 to rank 1): "${placement}".`);
  }
  if (ctx.hintCorners) {
    const scaled = ctx.hintCorners.map(([x, y]) => [Math.round(x * 1000), Math.round(y * 1000)]);
    hints.push(
      `Previous corners [a8, h8, h1, a1] in 0..1000 coords were ${JSON.stringify(scaled)} (re-locate accurately if the camera or board shifted).`
    );
  }

  const hintBlock = hints.length > 0 ? `\nContext:\n- ${hints.join('\n- ')}\n` : '';

  if (ctx.mode === 'calibrate') {
    return `Task: Calibrate the chessboard 8x8 playing grid corners and orientation.${hintBlock}
Return ONLY this JSON object:
{
  "boardVisible": true,
  "handPresent": false,
  "orientation": "white",
  "corners": {
    "a8": [x, y],
    "h8": [x, y],
    "h1": [x, y],
    "a1": [x, y]
  },
  "confidence": 0.92,
  "issues": []
}
Rules:
- If the board is missing, severely cropped, or blocked by a hand, set "boardVisible": false (or "handPresent": true) and explain briefly in "issues" (short strings).
- Coordinates must be [x, y] in 0..1000 representing the exact corners of the 8x8 playable squares (excluding border frame).`;
  }

  if (ctx.mode === 'resync') {
    return `Task: Read the physical chess pieces currently standing on the 8x8 board and compare with the expected position.${hintBlock}
Return ONLY this JSON object:
{
  "boardVisible": true,
  "handPresent": false,
  "orientation": "white",
  "fenPlacement": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR",
  "matchesExpected": false,
  "discrepancies": [
    { "square": "e2", "expected": "wP", "observed": "Empty" },
    { "square": "e4", "expected": "Empty", "observed": "wP" }
  ],
  "suggestedHint": "White pawn has moved from e2 to e4.",
  "confidence": 0.90,
  "issues": []
}
Rules:
- "fenPlacement" MUST be a valid 8-rank FEN piece-placement string from rank 8 down to rank 1, files a to h (uppercase = White PNBRQK, lowercase = Black pnbrqk, digits 1-8 = empty squares, each rank sums to 8).
- Piece labels in discrepancies must use: "Empty", "wP", "wN", "wB", "wR", "wQ", "wK", "bP", "bN", "bB", "bR", "bQ", "bK".
- Keep "suggestedHint" concise (max 1 sentence) and directly actionable for the player.`;
  }

  // calibrate_and_sync
  return `Task: Simultaneously calibrate the 8x8 playable grid corners AND read all physical pieces on the board.${hintBlock}
Return ONLY this JSON object:
{
  "boardVisible": true,
  "handPresent": false,
  "orientation": "white",
  "corners": {
    "a8": [x, y],
    "h8": [x, y],
    "h1": [x, y],
    "a1": [x, y]
  },
  "fenPlacement": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR",
  "matchesExpected": true,
  "discrepancies": [],
  "suggestedHint": "Board matches expected position.",
  "confidence": 0.91,
  "issues": []
}
Rules:
- Corners MUST be [x, y] in 0..1000 on the exact outer boundary of the 8x8 playing squares (excluding frame/border).
- "fenPlacement" MUST have 8 slash-separated ranks (rank 8 down to rank 1), each summing to exactly 8 squares.
- Piece labels in discrepancies: "Empty", "wP", "wN", "wB", "wR", "wQ", "wK", "bP", "bN", "bB", "bR", "bQ", "bK".`;
}
