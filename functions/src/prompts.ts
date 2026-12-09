export type VisionProxyMode = 'calibrate' | 'resync' | 'calibrate_and_sync' | 'disambiguate';

export interface PromptContext {
  mode: VisionProxyMode;
  expectedFen?: string;
  expectedOrientation?: 'white' | 'black';
  hintCorners?: [[number, number], [number, number], [number, number], [number, number]];
  legalMoves?: string[];
  pendingOpponentMove?: string;
  changedSquaresHint?: string[];
  hasBeforeAfterSplit?: boolean;
}

export const SYSTEM_PROMPT = `You are a precision computer-vision assistant for an Over-The-Board (OTB) chess camera app.
You analyze a single photo of a physical chessboard and ALWAYS return ONLY a single valid JSON object (no markdown fences, no commentary).

CRITICAL 2D & 3D GEOMETRY RULES:
- Locate the EXACT 4 outer corners of the 8x8 PLAYABLE SQUARE GRID (where the 64 alternating light/dark squares meet the board rim).
- NEVER include the wooden/vinyl/fabric outer border, printed algebraic letters/numbers outside the grid, chess clocks, or captured pieces sitting beside the board.
- CRITICAL 3D BOARD-PLANE RULE: Every corner MUST lie on the FLAT BOARD SURFACE (the table/mat plane at the BASES of the corner pieces) — NEVER on the tops/crowns of tall pieces (kings, queens, rooks, knights). If a far corner (such as a1 or a8 on a low-angle shot) is hidden behind tall pieces, extrapolate where the two straight outer square edges intersect on the flat board plane!
- Return coordinates as [x, y] integers in the range 0..1000, where [0, 0] is the top-left of the image and [1000, 1000] is the bottom-right.
- Corner mapping MUST match canonical chess squares AND follow CLOCKWISE order around the board perimeter when viewed from above:
  * "a8": outer corner of square a8 (LIGHT square; Black's queenside rook starting corner)
  * "h8": outer corner of square h8 (DARK square; Black's kingside rook starting corner)
  * "h1": outer corner of square h1 (LIGHT square; White's kingside rook starting corner)
  * "a1": outer corner of square a1 (DARK square; White's queenside rook starting corner)
- MANDATORY CHECK BEFORE OUTPUTTING:
  1. Going a8 -> h8 -> h1 -> a1 in image coordinates MUST trace CLOCKWISE around the board perimeter (never counter-clockwise!).
  2. Verify square colors: a1 is DARK, h1 is LIGHT, h8 is DARK, a8 is LIGHT.
  3. White pieces start on ranks 1-2 (between a1 and h1); Black pieces start on ranks 7-8 (between a8 and h8).
- Set "orientation": "white" if White's side (ranks 1-2) is closer to the bottom or left of the photo; "black" if Black's side (ranks 7-8) is closer to the bottom.`;

export function buildUserPrompt(ctx: PromptContext): string {
  const hints: string[] = [];

  if (ctx.expectedOrientation) {
    hints.push(
      `Expected orientation hint: "${ctx.expectedOrientation}" (verify visually from pieces/labels; override if clearly opposite).`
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
    return `Task: Calibrate the chessboard 8x8 playing-grid corners on the flat board plane and determine orientation.${hintBlock}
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
- All 4 corners MUST sit on the flat playing surface (at piece bases, extrapolating straight grid borders behind any tall pieces — NEVER on piece tops).
- Order a8 -> h8 -> h1 -> a1 MUST go CLOCKWISE around the board, with a1=DARK, h1=LIGHT, h8=DARK, a8=LIGHT.
- If the board is missing, severely cropped, or blocked by a hand, set "boardVisible": false (or "handPresent": true) and note briefly in "issues".`;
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
- CRITICAL: Visually verify EVERY square directly from the photo — NEVER blindly copy expectedFen! If a square expected to hold a piece is visibly empty, or a piece sits on a different square, you MUST report the true observed placement and list every discrepancy.
- Piece labels in discrepancies must use: "Empty", "wP", "wN", "wB", "wR", "wQ", "wK", "bP", "bN", "bB", "bR", "bQ", "bK".
- Keep "suggestedHint" concise (max 1 sentence) and directly actionable for the player.`;
  }

  if (ctx.mode === 'disambiguate') {
    const splitDesc = ctx.hasBeforeAfterSplit
      ? 'The image contains two clearly labeled panels of the cropped chessboard with the calibrated 8x8 blue square grid and rank/file labels (a-h, 1-8) overlaid: BEFORE (the known reference position) and AFTER (the current live camera frame). Compare BEFORE vs AFTER directly and read the exact blue grid cell containing the piece BASE.'
      : 'The image shows the current live cropped chessboard with the calibrated 8x8 blue square grid and rank/file labels (a-h, 1-8) overlaid.';

    const changedHint =
      ctx.changedSquaresHint && ctx.changedSquaresHint.length > 0
        ? `\n- Local visual sensor flagged changes near squares: ${ctx.changedSquaresHint.join(', ')} (note: on angled views, a tall piece can cast visual bleed 1-2 squares behind its base).`
        : '';

    if (ctx.pendingOpponentMove) {
      const replyMovesList =
        ctx.legalMoves && ctx.legalMoves.length > 0
          ? `\n- Player's legal reply moves AFTER "${ctx.pendingOpponentMove}" (format "uci (SAN)"): ${ctx.legalMoves.join(', ')}`
          : '';
      const comboRule = replyMovesList
        ? `\n  * "matched_opponent_and_player_move": STRICT — choose this ONLY if the expected opponent move IS executed AND a SECOND, DISTINCT piece of the player's color UNAMBIGUOUSLY moved between BEFORE and AFTER (its base clearly disappeared from its exact "from" square in BEFORE AND clearly appeared on its exact "to" square in AFTER, matching one UCI in the player's legal replies list above). Set "uci" to that PLAYER reply UCI.`
        : '';

      return `Task: Verify whether the opponent's expected move was executed on the physical board (or whether the player quickly played both the opponent's move and their own legal reply back-to-back).
${splitDesc}${hintBlock}
- Expected opponent move to verify: "${ctx.pendingOpponentMove}"${replyMovesList}${changedHint}

Return ONLY this JSON object:
{
  "verdict": "matched_opponent_move",
  "uci": "e2e4",
  "handPresent": false,
  "confidence": 0.95,
  "suggestedHint": "Confirmed opponent move e4 on the board.",
  "issues": []
}
Rules:
- "verdict" MUST be one of:
  * "matched_opponent_move": ONLY the expected opponent move IS now executed in the AFTER panel. Set "uci" to that opponent move's UCI string.${comboRule}
  * "unchanged": the board still looks like the BEFORE position (move not made yet). Set "uci": null.
  * "mismatch": a piece was moved to the wrong square, castling is incomplete, OR an extra non-legal/out-of-sync piece move occurred. Set "uci": null and give a concise 1-sentence fix in "suggestedHint".
  * "hand_present": a hand/arm is currently blocking the board. Set "uci": null.
- DEFAULT TO "matched_opponent_move" if only the opponent's piece moved! NEVER choose "matched_opponent_and_player_move" if the candidate reply's "from" square still contains the same piece in AFTER, or if the candidate reply's "to" square is visibly EMPTY in AFTER!
- NEVER force an out-of-sync board move onto a wrong legal move (e.g. if a pawn actually moved c6->c5 while expectedFen already had a pawn on c5, c4 is visibly empty — do NOT report c5c4; report "mismatch" or "matched_opponent_move").
- For sliding pieces (Rook, Queen, Bishop) moving along a rank or file, trace the ENTIRE line from the vacated square to locate the exact blue grid cell containing the piece's circular BASE in AFTER — confirm intermediate squares are visibly empty and never stop short on a closer empty square.
- Ignore shadows, lighting shifts, or tall pieces leaning over adjacent empty squares.`;
    }

    const movesList =
      ctx.legalMoves && ctx.legalMoves.length > 0
        ? `\n- Legal moves available from BEFORE position (format "uci (SAN)"): ${ctx.legalMoves.join(', ')}`
        : '';

    return `Task: Identify which single legal move (if any) was just played on the physical board.
${splitDesc}${hintBlock}${movesList}${changedHint}

Return ONLY this JSON object:
{
  "verdict": "matched_legal_move",
  "uci": "c7c6",
  "handPresent": false,
  "confidence": 0.94,
  "suggestedHint": "Black played c6 (c7 to c6).",
  "issues": []
}
Rules:
- "verdict" MUST be one of:
  * "matched_legal_move": a single legal move from the provided legal moves list was clearly played between BEFORE and AFTER. "uci" MUST exactly match one of the provided UCI strings!
  * "unchanged": no piece actually moved (only lighting/shadow/camera jitter). Set "uci": null.
  * "mismatch": an illegal move, multiple pieces moved, or half-completed castling occurred. Set "uci": null and explain concisely in "suggestedHint".
  * "hand_present": a hand/arm is currently blocking the board. Set "uci": null.
- Focus on the base square where a piece disappeared and the base square where it landed; ignore 3D projection of piece tops onto neighboring squares.
- CRITICAL FOR SLIDING PIECES (Rook, Queen, Bishop) ON OBLIQUE VIEWS: Trace the ENTIRE rank, file, or diagonal from the vacated origin square all the way to the far edge of the board in AFTER. Explicitly verify that closer candidate squares (e.g., d8/c8 or d1/c1) are visibly EMPTY before choosing a destination — never guess a closer empty square when the piece actually slid further (e.g., to b8/b1), even if the destination is near the far edge or partially behind a foreground piece!`;
  }

  // calibrate_and_sync
  return `Task: Simultaneously calibrate the 8x8 playable grid corners on the flat board plane AND read all physical pieces on the board.${hintBlock}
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
- Corners MUST be [x, y] in 0..1000 on the flat playing surface (at piece bases, extrapolating straight grid borders behind tall pieces — NEVER on piece tops), tracing CLOCKWISE a8 -> h8 -> h1 -> a1.
- "fenPlacement" MUST have 8 slash-separated ranks (rank 8 down to rank 1), each summing to exactly 8 squares.
- CRITICAL: Visually verify EVERY square directly from the photo — NEVER blindly copy expectedFen! If an expected piece is missing from its square or sits on a different square, report the actual observed FEN and list every discrepancy.
- Piece labels in discrepancies: "Empty", "wP", "wN", "wB", "wR", "wQ", "wK", "bP", "bN", "bB", "bR", "bQ", "bK".`;
}
