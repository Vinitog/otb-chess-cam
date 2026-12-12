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
  hasGridOverlay?: boolean;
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

export const PIECE_AUDIT_SYSTEM_PROMPT = `You are a precision computer-vision assistant for an Over-The-Board (OTB) chess camera app.
You analyze cropped chessboard images (with an optional calibrated 8x8 blue square grid and per-square coordinate labels) and ALWAYS return ONLY a single valid JSON object (no markdown fences, no commentary).

CRITICAL 3D PIECE-BASE RULE:
- On angled views, tall pieces (kings, queens, bishops, knights, rooks) lean 1-2 squares toward the top of the image.
- ALWAYS trace each piece down to its circular BASE touching the flat board plane to identify the exact labeled square it stands on — NEVER assign a piece to the empty square its leaning head/mitre/crown overlaps.
- Keep internal reasoning brief and focused strictly on changed or suspicious squares rather than narrating every unchanged square.`;

export function buildSystemPrompt(mode: VisionProxyMode): string {
  if (mode === 'resync' || mode === 'disambiguate') {
    return PIECE_AUDIT_SYSTEM_PROMPT;
  }
  return SYSTEM_PROMPT;
}

const PIECE_LETTER_NAME: Record<string, string> = {
  P: 'Pawn',
  N: 'Knight',
  B: 'Bishop',
  R: 'Rook',
  Q: 'Queen',
  K: 'King',
};

function formatExpectedPiecesList(fenPlacement: string): string | null {
  const ranks = fenPlacement.trim().split('/');
  if (ranks.length !== 8) return null;
  const files = 'abcdefgh';
  const white: string[] = [];
  const black: string[] = [];

  for (let r = 0; r < 8; r++) {
    const rankNum = 8 - r;
    let f = 0;
    for (const ch of ranks[r]) {
      if (ch >= '1' && ch <= '8') {
        f += Number(ch);
      } else if (f < 8) {
        const sq = `${files[f]}${rankNum}`;
        const upper = ch.toUpperCase();
        const name = PIECE_LETTER_NAME[upper];
        if (!name) return null;
        if (ch === upper) {
          white.push(`${upper === 'P' ? 'P' : upper}${sq}`);
        } else {
          black.push(`${upper === 'P' ? 'p' : ch}${sq}`);
        }
        f += 1;
      } else {
        return null;
      }
    }
    if (f !== 8) return null;
  }

  return `White: ${white.join(', ') || 'none'} | Black: ${black.join(', ') || 'none'}`;
}

export function buildUserPrompt(ctx: PromptContext): string {
  const hints: string[] = [];

  if (ctx.expectedOrientation) {
    hints.push(
      `Expected orientation hint: "${ctx.expectedOrientation}" (verify visually from pieces/labels; override if clearly opposite).`
    );
  }
  if (ctx.expectedFen && ctx.mode === 'disambiguate') {
    const placement = ctx.expectedFen.trim().split(/\s+/)[0];
    hints.push(`BEFORE reference position FEN placement (rank 8 to rank 1): "${placement}".`);
  }
  if (ctx.hintCorners && (ctx.mode === 'calibrate' || ctx.mode === 'calibrate_and_sync')) {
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
    const gridDesc = ctx.hasGridOverlay
      ? 'The image is cropped upright around the chessboard with the calibrated 8x8 blue square grid, outer rank/file labels (a-h, 1-8), and per-square coordinate labels (a8..h1) stamped in the corner of every cell. For EVERY piece, trace down to its circular BASE on the flat board surface to read the exact labeled cell it stands on — on angled views tall pieces lean 1-2 cells toward the top of the image; ALWAYS use the circular BASE, NEVER the leaning head/crown!'
      : 'Read every physical piece directly from the 8x8 chessboard in the photo, tracing each piece down to its circular BASE on the flat board surface.';

    const expectedPlacement = ctx.expectedFen ? ctx.expectedFen.trim().split(/\s+/)[0] : null;
    const expectedList = expectedPlacement ? formatExpectedPiecesList(expectedPlacement) : null;

    if (expectedPlacement && expectedList) {
      return `Task: Perform a strict, skeptical visual audit of the physical chessboard against the expected game position below, and return the TRUE observed "fenPlacement" of what is physically standing on the board.
${gridDesc}${hintBlock}
Expected position hypothesis to AUDIT skeptically (DO NOT blindly trust!):
- Expected FEN placement: "${expectedPlacement}"
- Expected pieces by square (uppercase=White PNBRQK, lowercase=Black pnbrqk): ${expectedList}

Return ONLY this JSON object:
{
  "boardVisible": true,
  "handPresent": false,
  "orientation": "white",
  "fenPlacement": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR",
  "confidence": 0.92,
  "issues": []
}
Rules:
- "fenPlacement" MUST be a valid 8-rank FEN piece-placement string from rank 8 down to rank 1, files a to h (uppercase = White PNBRQK, lowercase = Black pnbrqk, digits 1-8 = empty squares, each rank sums to exactly 8).
- MANDATORY 2-PASS SKEPTICAL AUDIT:
  1. EMPTY-SQUARE SWEEP (ANTI-BIAS): Scan EVERY square that is expected to be EMPTY (especially the middle of the board, ranks 3-6, and any open lines) for a piece's circular BASE actually sitting on that cell! Players frequently leave stray pawns from a previous game (e.g. on d5/e6/c3) or play an unsubmitted move. If a piece's circular base is visibly standing on an expected-empty cell, you MUST report that piece there in "fenPlacement"! (Ignore a tall neighboring piece merely leaning across an empty square with no base inside it.)
  2. OCCUPIED-SQUARE VERIFICATION (ANTI-PARALLAX + ANTI-BIAS): Check EVERY expected piece in the list above at its exact labeled blue grid cell on the flat board plane:
     - If a piece's circular base stands on its expected labeled cell, KEEP it on that cell — NEVER shift pieces 1 file toward the top of the image because their upper bodies lean into the neighboring row!
     - If an expected-occupied cell is visibly BARE/EMPTY (no circular base touching that cell), or clearly holds the wrong color or clearly wrong piece type (e.g. swapped Bishop/Knight or King/Queen), you MUST update "fenPlacement" to report what is truly there!
- NEVER blindly copy Expected FEN when a square is clearly empty or holds a stray/moved/swapped piece, AND NEVER invent false shifts when a piece's circular base is actually sitting on its expected cell.
- Keep your internal reasoning brief and focused on squares that differ or look suspicious rather than listing all 64 unchanged squares one by one.`;
    }

    return `Task: Perform a completely independent, blind visual inventory of ALL physical chess pieces currently standing on the 8x8 board.
${gridDesc}${hintBlock}
Return ONLY this JSON object:
{
  "boardVisible": true,
  "handPresent": false,
  "orientation": "white",
  "fenPlacement": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR",
  "confidence": 0.90,
  "issues": []
}
Rules:
- "fenPlacement" MUST be a valid 8-rank FEN piece-placement string from rank 8 down to rank 1, files a to h (uppercase = White PNBRQK, lowercase = Black pnbrqk, digits 1-8 = empty squares, each rank sums to exactly 8).
- Scan methodically rank by rank from rank 8 down to rank 1, file a through file h, verifying each piece's color, silhouette (Pawn, Knight, Bishop, Rook, Queen, King), and the exact labeled cell containing its circular BASE.
- Do NOT assume any standard opening or expected position — report ONLY what is visibly standing on each square in this photo.
- If a square only shows a tall neighboring piece leaning across it (no circular base on that square), that square is EMPTY.`;
  }

  if (ctx.mode === 'disambiguate') {
    const splitDesc = ctx.hasBeforeAfterSplit
      ? 'The image contains two clearly labeled panels of the cropped chessboard with the calibrated 8x8 blue square grid, outer rank/file labels (a-h, 1-8), and per-square coordinate labels (a8..h1) stamped in the corner of every cell: BEFORE (the reference frame) and AFTER (the current live camera frame). Compare BEFORE vs AFTER directly and trace each piece down to its circular BASE on the flat board surface to read the exact labeled cell it stands on.'
      : 'The image shows the current live cropped chessboard with the calibrated 8x8 blue square grid, outer rank/file labels (a-h, 1-8), and per-square coordinate labels (a8..h1) stamped in the corner of every cell.';

    const changedHint =
      ctx.changedSquaresHint && ctx.changedSquaresHint.length > 0
        ? `\n- Local pixel-diff sensor noticed changes near: ${ctx.changedSquaresHint.join(', ')} (Note: this can include glare, shadows, rim jitter, or 3D piece tops leaning 1-2 squares above their true base — verify directly from BEFORE vs AFTER, and if an unexpected square changed while the expected destination is missing, inspect BOTH squares extra carefully!).`
        : '';

    if (ctx.pendingOpponentMove) {
      const replyMovesList =
        ctx.legalMoves && ctx.legalMoves.length > 0
          ? `\n- Player's legal reply moves AFTER "${ctx.pendingOpponentMove}" (format "uci (SAN)"): ${ctx.legalMoves.join(', ')}`
          : '';
      const comboRule = replyMovesList
        ? `\n  * "matched_opponent_and_player_move": STRICT — choose this ONLY if the expected opponent move passes Steps 1–3 below AND a SECOND, DISTINCT piece of the player's color UNAMBIGUOUSLY moved between BEFORE and AFTER (its base clearly disappeared from its exact "from" square in BEFORE AND clearly appeared on its exact "to" square in AFTER, matching one UCI in the player's legal replies list above). Set "uci" to that PLAYER reply UCI.`
        : '';

      return `Task: Strictly verify whether the opponent's expected move was accurately executed on the physical board (or whether the player made a mistake/illegal placement, has not moved yet, or quickly played both the opponent's move and their own legal reply back-to-back).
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
  * "matched_opponent_move": ONLY when the expected opponent move passes ALL 4 verification steps below AND no other piece moved. Set "uci" to that opponent move's UCI string.${comboRule}
  * "unchanged": the board still looks like the BEFORE position (move not made yet). Set "uci": null.
  * "mismatch": the opponent's piece was placed on the WRONG square (even 1 square off!), the wrong piece was moved, a piece was removed/missing from the expected destination, castling is incomplete, OR an extra non-legal/out-of-sync piece move occurred. Set "uci": null and give a concise 1-sentence spoken fix in "suggestedHint" (e.g. "Wrong square: move the black pawn from d6 to e6." or "Black bishop is missing from e7; place it on e7.").
  * "hand_present": a hand/arm is currently blocking the board. Set "uci": null.
- NEVER assume the human placed the opponent's piece on the right square! Players frequently drop a piece on an adjacent file/rank (e.g. d6 instead of e6, or e6 instead of e7) or remove the wrong piece.
- MANDATORY 4-STEP VERIFICATION BEFORE OUTPUTTING "matched_opponent_move" OR "matched_opponent_and_player_move":
  1. UNCHANGED CHECK: Compare BEFORE vs AFTER directly. If every piece is standing in the same place, return "verdict": "unchanged" with "uci": null.
  2. EXACT ORIGIN CHECK: Inspect the expected opponent move's exact "from" square in BEFORE vs AFTER. The expected opponent piece MUST be visibly GONE from "from" in AFTER (for castling, BOTH king and rook must have vacated their origin squares).
  3. EXACT DESTINATION BASE CHECK (CRITICAL): Inspect the expected opponent move's exact "to" square in AFTER by tracing down to the flat board plane inside that exact blue grid cell. Confirm the moved opponent piece's circular BASE is standing INSIDE that exact "to" square — NOT on a neighboring square and NOT absent! (For castling, verify BOTH king and rook bases on their exact destination squares.) If the expected "to" square is visibly EMPTY in AFTER (except when a verified player reply in "matched_opponent_and_player_move" is a direct recapture ON that exact square) or the piece actually landed on a different square, you MUST return "verdict": "mismatch" with "uci": null!
  4. NO EXTRA UNEXPLAINED CHANGES (CHECK FOR COMBO REPLY): Actively inspect EVERY square in the local pixel-diff hint outside the opponent move's origin/destination (and scan the player's pieces) between BEFORE and AFTER. If a player piece ALSO moved (its base clearly vacated its origin in BEFORE and landed on a legal reply square in AFTER), you MUST return "verdict": "matched_opponent_and_player_move" with that player reply UCI — NEVER return "matched_opponent_move" when a player piece also moved! If an extra piece was removed or displaced illegally, return "verdict": "mismatch" with "uci": null!
- NEVER choose "matched_opponent_and_player_move" if the candidate reply's "from" square still contains the same piece in AFTER, or if the candidate reply's "to" square is visibly EMPTY in AFTER (a tall piece leaning across an adjacent square does NOT have its circular base on that square!).
- If BEFORE itself visibly contradicts the BEFORE expected FEN (e.g. an earlier move is missing from BEFORE), inspect AFTER directly against the expected position after "${ctx.pendingOpponentMove}": do NOT invent a hallucinated reply UCI based on stale BEFORE differences — confirm "matched_opponent_move" if AFTER matches the expected post-opponent position, or return "verdict": "mismatch" with "uci": null if AFTER itself is out of sync.
- NEVER force an out-of-sync board move onto a wrong legal move (e.g. if a pawn actually moved c6->c5 while expectedFen already had a pawn on c5, c4 is visibly empty — do NOT report c5c4; report "mismatch").
- For sliding pieces (Rook, Queen, Bishop) moving along a rank, file, or diagonal, trace the ENTIRE line from the vacated square to locate the exact blue grid cell containing the piece's circular BASE in AFTER — confirm intermediate squares are visibly empty and never stop short on a closer empty square.
- Ignore shadows, lighting shifts, or tall pieces leaning over adjacent empty squares.`;
    }

    const movesList =
      ctx.legalMoves && ctx.legalMoves.length > 0
        ? `\n- Legal moves available from BEFORE position (format "uci (SAN)"): ${ctx.legalMoves.join(', ')}`
        : '';

    return `Task: Identify which single legal move (if any) was just played on the physical board between BEFORE and AFTER.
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
  * "matched_legal_move": a single legal move from the provided legal moves list was UNAMBIGUOUSLY played between BEFORE and AFTER. "uci" MUST exactly match one of the provided UCI strings!
  * "unchanged": no piece actually moved between BEFORE and AFTER (only lighting/glare/shadow/camera jitter). Set "uci": null.
  * "mismatch": an illegal move, multiple pieces moved, or half-completed castling occurred. Set "uci": null and explain concisely in "suggestedHint".
  * "hand_present": a hand/arm is currently blocking the board. Set "uci": null.
- MANDATORY 4-STEP CHECK BEFORE OUTPUTTING "matched_legal_move":
  1. UNCHANGED CHECK: First compare BEFORE vs AFTER directly. If every piece is standing in the same place in BEFORE and AFTER, you MUST return "verdict": "unchanged" with "uci": null — NEVER invent or force a move because of a noisy sensor hint or a discrepancy with expectedFen!
  2. ORIGIN CHECK: Inspect the candidate move's exact "from" square in BEFORE vs AFTER. The piece on "from" in BEFORE MUST be visibly GONE in AFTER! If the same piece is still sitting on "from" in AFTER (e.g. a knight still visibly sitting on b8), ELIMINATE that candidate immediately!
  3. DESTINATION BASE CHECK: Locate the circular BASE (where the piece touches the flat board surface, NEVER its leaning top/mitre/head!) of the newly arrived piece in AFTER. On angled views, a tall piece (bishop, knight, rook, queen, king) leans across the adjacent square toward the top of the image — trace down to its circular base to read the true "to" square, and confirm that base was NOT there in BEFORE!
  4. PIECE TYPE CHECK: Confirm the piece silhouette that disappeared from "from" and appeared on "to" matches the UCI move (e.g. Bishop vs Knight vs Pawn).
- CRITICAL FOR SLIDING PIECES (Rook, Queen, Bishop) ON OBLIQUE VIEWS: Trace the ENTIRE rank, file, or diagonal from the vacated origin square all the way to the far edge of the board in AFTER. Explicitly verify that closer candidate squares (e.g., d8/c8 or d1/c1) are visibly EMPTY before choosing a destination — never guess a closer empty square when the piece actually slid further (e.g., to b8/b1), even if the destination is near the far edge or partially behind a foreground piece!`;
  }

  // calibrate_and_sync (100% blind piece reading — never bias with expectedFen!)
  return `Task: Simultaneously calibrate the 8x8 playable grid corners on the flat board plane AND perform an independent, blind visual inventory of all physical pieces on the board.${hintBlock}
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
  "confidence": 0.91,
  "issues": []
}
Rules:
- Corners MUST be [x, y] in 0..1000 on the flat playing surface (at piece bases, extrapolating straight grid borders behind tall pieces — NEVER on piece tops), tracing CLOCKWISE a8 -> h8 -> h1 -> a1.
- "fenPlacement" MUST have 8 slash-separated ranks (rank 8 down to rank 1, files a to h), each summing to exactly 8 squares (uppercase = White PNBRQK, lowercase = Black pnbrqk, digits 1-8 = empty).
- Scan methodically rank by rank from the photo, tracing each piece down to its circular BASE on the flat board plane — ignore tall piece tops leaning across adjacent empty squares.`;
}
