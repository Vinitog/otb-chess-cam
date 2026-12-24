export type VisionProxyMode = 'calibrate' | 'resync' | 'calibrate_and_sync' | 'disambiguate';

export type PerspectiveLeanAxis = 'h_to_a' | 'a_to_h' | '1_to_8' | '8_to_1' | 'overhead';

export type DiagramLayoutKey =
  | 'files_a_to_h_ranks_1_to_8'
  | 'files_h_to_a_ranks_8_to_1'
  | 'ranks_8_to_1_files_a_to_h'
  | 'ranks_1_to_8_files_h_to_a';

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
  hasExpectedDiagram?: boolean;
  perspectiveLeanAxis?: PerspectiveLeanAxis;
  diagramLayout?: DiagramLayoutKey;
  /** Where the labelled image has coordinates. Missing means every square (older clients). */
  labelStyle?: 'edge' | 'every_square';
  /** A second image shows the same view larger, with nothing drawn on it. */
  hasCleanPhoto?: boolean;
}

export function describeLeanAxis(
  axis?: PerspectiveLeanAxis,
  labelStyle?: PromptContext['labelStyle']
): string {
  switch (axis) {
    case 'h_to_a':
      return 'On this oblique angle, tall pieces lean 1-2 squares UPWARD toward the top of the image along the file axis (from file h toward file a: h->g->f->e->d->c->b->a).';
    case 'a_to_h':
      return 'On this oblique angle, tall pieces lean 1-2 squares UPWARD toward the top of the image along the file axis (from file a toward file h: a->b->c->d->e->f->g->h).';
    case '1_to_8':
      return 'On this oblique angle, tall pieces lean 1-2 squares UPWARD toward the top of the image along the rank axis (from rank 1 toward rank 8: 1->2->3->4->5->6->7->8).';
    case '8_to_1':
      return 'On this oblique angle, tall pieces lean 1-2 squares UPWARD toward the top of the image along the rank axis (from rank 8 toward rank 1: 8->7->6->5->4->3->2->1).';
    case 'overhead':
      return `The camera is nearly top-down with minimal lean; still verify each piece circular BASE inside its ${labeledWord(labelStyle)}blue cell.`;
    default:
      return 'On angled views, tall pieces (kings, queens, bishops, knights, rooks) lean 1-2 squares toward the top of the image.';
  }
}

export function describeDiagramLayout(layout?: DiagramLayoutKey): string {
  switch (layout) {
    case 'files_a_to_h_ranks_1_to_8':
      return 'files a..h top-to-bottom, ranks 1..8 left-to-right';
    case 'files_h_to_a_ranks_8_to_1':
      return 'files h..a top-to-bottom, ranks 8..1 left-to-right';
    case 'ranks_1_to_8_files_h_to_a':
      return 'ranks 1..8 top-to-bottom, files h..a left-to-right';
    case 'ranks_8_to_1_files_a_to_h':
    default:
      return 'ranks 8..1 top-to-bottom, files a..h left-to-right';
  }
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

const PER_SQUARE_LABELS_PHRASE =
  '(with an optional calibrated 8x8 blue square grid and per-square coordinate labels)';
const EDGE_LABELS_PHRASE =
  '(one with a calibrated 8x8 blue square grid and rank/file labels around the edge, and usually a second, clean copy)';

export const PIECE_AUDIT_SYSTEM_PROMPT = `You are a precision computer-vision assistant for an Over-The-Board (OTB) chess camera app.
You analyze cropped chessboard images ${PER_SQUARE_LABELS_PHRASE} and ALWAYS return ONLY a single valid JSON object (no markdown fences, no commentary).

CRITICAL 3D PIECE-BASE & PARALLAX RULES:
- On angled views, tall pieces (kings, queens, bishops, knights, rooks, and even pawns) lean 1-2 squares toward the top of the image.
- ALWAYS trace every piece straight down to its circular BASE resting flat on the board surface to identify the exact labeled square it occupies.
- NEVER place a piece on an empty square merely because a neighboring piece's head, mitre, crown, or spire leans across that square (or overlaps its coordinate badge).
- NEVER double-count a leaning piece as two pieces on adjacent squares!
- Keep internal reasoning brief and focused strictly on changed or suspicious squares rather than narrating every unchanged square.`;

/** Only the older style writes the coordinate inside each square. */
function labeledWord(labelStyle: PromptContext['labelStyle']): string {
  return labelStyle === 'edge' ? '' : 'labeled ';
}

/** How the labelled image shows coordinates, e.g. for "with the calibrated 8x8 blue square grid, ...". */
function describeSquareLabels(labelStyle: PromptContext['labelStyle'], where: string): string {
  return labelStyle === 'edge'
    ? 'and rank/file labels (a-h, 1-8) around the edge of the board. The squares themselves carry no text: find a square by following its file and rank in from the edge labels'
    : `outer rank/file labels (a-h, 1-8), and per-square coordinate labels (a8..h1) stamped ${where}`;
}

/** Tells the model what the second, clean image is for. Empty when there is none. */
function describeCleanPhoto(ctx: PromptContext, contents: string): string {
  if (!ctx.hasCleanPhoto) return '';
  return `
- YOU GET TWO IMAGES MADE FROM THE SAME CAMERA PHOTOS. IMAGE 1 is the labelled image described above. IMAGE 2 shows ${contents}: same crop, same direction, but with nothing drawn on it and usually sharper.
- Use IMAGE 2 to see WHAT is standing on the board (piece type, color, bare square, hand). Use IMAGE 1 to work out WHICH square it is. If a grid line or label makes something hard to see in IMAGE 1, trust IMAGE 2.`;
}

export function buildSystemPrompt(
  mode: VisionProxyMode,
  perspectiveLeanAxis?: PerspectiveLeanAxis,
  labelStyle?: PromptContext['labelStyle']
): string {
  if (mode === 'resync' || mode === 'disambiguate') {
    const audit =
      labelStyle === 'edge'
        ? PIECE_AUDIT_SYSTEM_PROMPT.replace(PER_SQUARE_LABELS_PHRASE, EDGE_LABELS_PHRASE)
            .replace(' (or overlaps its coordinate badge)', '')
            .replace('the exact labeled square', 'the exact square')
        : PIECE_AUDIT_SYSTEM_PROMPT;
    if (perspectiveLeanAxis) {
      return `${audit}\n- CAMERA ANGLE: ${describeLeanAxis(perspectiveLeanAxis, labelStyle)}`;
    }
    return audit;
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

export function summarizeExpectedPieceCounts(fenPlacement: string): string | null {
  const ranks = fenPlacement.trim().split('/');
  if (ranks.length !== 8) return null;
  const counts: Record<string, number> = {};
  let wTot = 0;
  let bTot = 0;
  for (const rank of ranks) {
    let f = 0;
    for (const ch of rank) {
      if (ch >= '1' && ch <= '8') {
        f += Number(ch);
      } else if (PIECE_LETTER_NAME[ch.toUpperCase()]) {
        counts[ch] = (counts[ch] || 0) + 1;
        if (ch === ch.toUpperCase()) wTot++;
        else bTot++;
        f += 1;
      } else {
        return null;
      }
    }
    if (f !== 8) return null;
  }
  const fmt = (chars: string[]) =>
    chars
      .map((c) => `${counts[c] || 0}${c}`)
      .filter((s) => !s.startsWith('0'))
      .join(' ') || 'none';
  return `White (${wTot} total): ${fmt(['K', 'Q', 'R', 'B', 'N', 'P'])} | Black (${bTot} total): ${fmt(['k', 'q', 'r', 'b', 'n', 'p'])}`;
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
    hints.push(`BEFORE expected FEN placement (rank 8 to rank 1): "${placement}".`);
  }
  if (ctx.hintCorners && (ctx.mode === 'calibrate' || ctx.mode === 'calibrate_and_sync')) {
    const scaled = ctx.hintCorners.map(([x, y]) => [Math.round(x * 1000), Math.round(y * 1000)]);
    hints.push(
      `Previous corners [a8, h8, h1, a1] in 0..1000 coords were ${JSON.stringify(scaled)} (re-locate accurately if the camera or board shifted).`
    );
  }

  const hintBlock = hints.length > 0 ? `\nContext:\n- ${hints.join('\n- ')}\n` : '';
  const leanGuidance = describeLeanAxis(ctx.perspectiveLeanAxis, ctx.labelStyle);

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
    const expectedPlacement = ctx.expectedFen ? ctx.expectedFen.trim().split(/\s+/)[0] : null;
    const expectedList = expectedPlacement ? formatExpectedPiecesList(expectedPlacement) : null;
    const expectedCounts = expectedPlacement
      ? summarizeExpectedPieceCounts(expectedPlacement)
      : null;

    if (ctx.hasExpectedDiagram && expectedPlacement) {
      const layoutDesc = describeDiagramLayout(ctx.diagramLayout);
      const pendingNote = ctx.pendingOpponentMove
        ? `\n- Context: An opponent move "${ctx.pendingOpponentMove}" was already applied to the EXPECTED POSITION diagram (check whether the live board already reflects it, is still missing it, or also has a player move).`
        : '';

      return `Task: Visually compare the clean 2D EXPECTED POSITION diagram (first/top panel) against the cropped LIVE CAMERA photo (second/bottom panel), oriented in the EXACT same direction (${layoutDesc}), and list ONLY the squares where the live board VISIBLY differs from the expected diagram!
${ctx.labelStyle === 'edge' ? `The LIVE CAMERA photo has the calibrated 8x8 blue square grid ${describeSquareLabels('edge', '')}.\n` : ''}${leanGuidance}${describeCleanPhoto(ctx, 'only the LIVE CAMERA photo, without the diagram')}${hintBlock}
- Expected piece counts (for sanity checking): ${expectedCounts ?? 'standard set'}${pendingNote}

Return ONLY this JSON object:
{
  "boardVisible": true,
  "handPresent": false,
  "orientation": "${ctx.expectedOrientation ?? 'white'}",
  "matchesExpected": false,
  "changes": [
    { "square": "f6", "expected": "wQ", "observed": "Empty" },
    { "square": "h6", "expected": "Empty", "observed": "wQ" }
  ],
  "confidence": 0.95,
  "issues": []
}
Rules:
- Valid values for "expected" and "observed": "Empty", "wP", "wN", "wB", "wR", "wQ", "wK", "bP", "bN", "bB", "bR", "bQ", "bK".
- STEP 0 — LIVE CAMERA HAND/ARM CHECK (CHECK FIRST!): Inspect the ENTIRE LIVE CAMERA panel (center, edges, and corners) BEFORE comparing squares! If ANY human hand, fingers, wrist, or forearm is over the playable board or lifting/holding a piece in LIVE CAMERA, immediately return "handPresent": true, "matchesExpected": false, "changes": [] — NEVER hallucinate piece changes behind an arm or hand!
- STEP 1 — VISUAL DIFF SQUARE BY SQUARE: Compare EXPECTED POSITION vs LIVE CAMERA carefully:
  * Check every expected-EMPTY square: is there a circular piece BASE physically standing on that square in LIVE CAMERA? (Check foreground and open squares actively — NEVER blindly assume matchesExpected=true!) If YES, add it to "changes".
  * Check every expected-OCCUPIED square: is that square visibly BARE/EMPTY or holding a clearly DIFFERENT piece/color in LIVE CAMERA? If YES, add it to "changes".
  * If an expected piece is partially occluded behind a taller foreground piece and you CANNOT clearly confirm the square is bare/empty, KEEP it unchanged — never report a speculative change on an occluded square!
- STEP 2 — ANTI-PARALLAX & PIECE CONSERVATION CHECK: Before finalizing "changes", verify your resulting board does NOT invent extra phantom pieces (e.g., >8 pawns or >16 pieces per side, or extra pawns/bishops/knights above ${expectedCounts ?? 'expected counts'}) by double-counting a leaning piece's head on the adjacent row/file. Remove any parallax double-counts!
- Only return "matchesExpected": true and "changes": [] if every piece in EXPECTED POSITION genuinely matches LIVE CAMERA.`;
    }

    const gridDesc = ctx.hasGridOverlay
      ? `The image is cropped upright around the chessboard with the calibrated 8x8 blue square grid, ${describeSquareLabels(ctx.labelStyle, 'in the corner of every cell')}. For EVERY piece, trace down to its circular BASE on the flat board surface to read the exact ${labeledWord(ctx.labelStyle)}cell it stands on — never assign a piece to the empty cell its leaning head/crown overlaps!${describeCleanPhoto(ctx, 'the same photo')}`
      : 'Read every physical piece directly from the 8x8 chessboard in the photo, tracing each piece down to its circular BASE on the flat board surface.';

    if (expectedPlacement && expectedList) {
      return `Task: Perform a strict, skeptical visual audit of the physical chessboard against the expected game position below, and return the TRUE observed "fenPlacement" of what is physically standing on the board.
${gridDesc}
${leanGuidance}${hintBlock}
Expected position hypothesis to AUDIT skeptically (DO NOT blindly trust!):
- Expected FEN placement: "${expectedPlacement}"
- Expected pieces by square (uppercase=White PNBRQK, lowercase=Black pnbrqk): ${expectedList}
- Expected piece counts: ${expectedCounts ?? 'standard set'}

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
- FIRST CHECK HAND/OCCLUSION: If a hand, fingers, or forearm is visibly over the board or lifting/holding a piece, set "handPresent": true and "fenPlacement": null — NEVER guess or hallucinate pieces behind an arm/hand!
- "fenPlacement" MUST be a valid 8-rank FEN piece-placement string from rank 8 down to rank 1, files a to h (uppercase = White PNBRQK, lowercase = Black pnbrqk, digits 1-8 = empty squares, each rank sums to exactly 8).
- PIECE CONSERVATION (CRITICAL ANTI-DOUBLE-COUNT): On a real chess board, pieces can move or be captured, NEVER multiply! Before outputting "fenPlacement", count every piece type: NEVER exceed 8 pawns or 16 pieces per side, and if your draft FEN has more pieces/pawns than Expected piece counts (${expectedCounts ?? 'expected'}), re-inspect leaning heads vs circular bases and remove the phantom duplicate!
- MANDATORY 2-PASS SKEPTICAL AUDIT:
  1. EMPTY-SQUARE SWEEP (ANTI-BIAS): Scan EVERY square that is expected to be EMPTY (especially foreground and open lines) for a piece's circular BASE actually sitting on that cell! If a piece's circular base is visibly standing on an expected-empty cell, you MUST report that piece there in "fenPlacement" — NEVER blindly copy Expected FEN!
  2. OCCUPIED-SQUARE VERIFICATION (ANTI-PARALLAX + ANTI-BIAS): Check EVERY expected piece at its exact ${labeledWord(ctx.labelStyle)}blue grid cell on the flat board plane:
     - If a piece's circular base stands on its expected ${labeledWord(ctx.labelStyle)}cell, KEEP it on that cell — NEVER shift pieces toward the top of the image because their upper bodies lean into the neighboring row!
     - If an expected-occupied cell is visibly BARE/EMPTY, or clearly holds the wrong color or piece type, update "fenPlacement" to report what is truly there.`;
    }

    return `Task: Perform a completely independent, blind visual inventory of ALL physical chess pieces currently standing on the 8x8 board.
${gridDesc}
${leanGuidance}${hintBlock}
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
- If a hand, fingers, or forearm is visibly over the board or holding a piece, set "handPresent": true and "fenPlacement": null.
- "fenPlacement" MUST be a valid 8-rank FEN piece-placement string from rank 8 down to rank 1, files a to h (uppercase = White PNBRQK, lowercase = Black pnbrqk, digits 1-8 = empty squares, each rank sums to exactly 8).
- Scan methodically rank by rank from rank 8 down to rank 1, file a through file h, verifying each piece's color, silhouette (Pawn, Knight, Bishop, Rook, Queen, King), and the exact ${labeledWord(ctx.labelStyle)}cell containing its circular BASE.
- Do NOT assume any standard opening or expected position — report ONLY what is visibly standing on each square in this photo.
- If a square only shows a tall neighboring piece leaning across it (no circular base on that square), that square is EMPTY.`;
  }

  if (ctx.mode === 'disambiguate') {
    // Intentionally omit raw changedSquaresHint from the prompt text so noisy pixel-diff
    // shadows/rim jitter never anchor the VLM into hallucinating moves on unchanged boards.
    const splitDesc = ctx.hasBeforeAfterSplit
      ? `The image shows BEFORE (top/first panel) and AFTER (bottom/second panel) of the cropped chessboard with the calibrated 8x8 blue square grid, ${describeSquareLabels(ctx.labelStyle, 'inside every cell')}. Compare BEFORE vs AFTER directly, tracing EVERY piece down to its circular BASE on the flat board plane.${describeCleanPhoto(ctx, 'the same BEFORE (top/first panel) and AFTER (bottom/second panel)')}`
      : `The image shows the current live cropped chessboard with the calibrated 8x8 blue square grid, ${describeSquareLabels(ctx.labelStyle, 'inside every cell')}.${describeCleanPhoto(ctx, 'the same photo')}`;

    if (ctx.pendingOpponentMove) {
      const oppUci = ctx.pendingOpponentMove.trim().split(/[\s(]+/)[0] || ctx.pendingOpponentMove;
      const replyMovesList =
        ctx.legalMoves && ctx.legalMoves.length > 0
          ? `\n- Player's legal reply moves AFTER "${ctx.pendingOpponentMove}" (format "uci (SAN)"): ${ctx.legalMoves.join(', ')}`
          : '';
      const comboRule = replyMovesList
        ? `\n  * "matched_opponent_and_player_move": STRICT — choose this ONLY if (a) "${ctx.pendingOpponentMove}" is executed in AFTER (per Step 3) AND (b) a SECOND, DISTINCT piece of the player's color unmistakably VACATED its origin square AND its circular BASE is unmistakably standing on a legal reply destination square in AFTER (NEVER pick a destination square that is visibly empty in AFTER!). Set "uci" to that PLAYER reply UCI.`
        : '';

      return `Task: Strictly verify whether the opponent's expected move was accurately executed on the physical board (or whether the board is unchanged, the player placed a piece on the wrong square/made an illegal move, a hand is blocking the board, or the player quickly executed both the opponent's move and their own legal reply back-to-back).
${splitDesc}
${leanGuidance}${hintBlock}
- Expected opponent move to verify: "${ctx.pendingOpponentMove}"${replyMovesList}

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
  * "matched_opponent_move": ONLY when the expected opponent move passes ALL verification steps below AND no other piece moved. Set "uci" to "${oppUci}".${comboRule}
  * "unchanged": the board still looks like the BEFORE position (move not made yet; only shadow/lighting shifts). Set "uci": null.
  * "mismatch": the opponent's piece was placed on the WRONG square (even 1 square off!), the wrong piece was moved, a piece was removed/missing from the expected destination, castling is incomplete, OR an extra non-legal/out-of-sync piece move occurred. Set "uci": null and give a concise 1-sentence spoken fix in "suggestedHint" using plain English piece names (e.g. "Wrong square: move the black pawn from d6 to e6." or "Black bishop is missing from e7; place it on e7." — NEVER use raw abbreviations like "wP" or "bN").
  * "hand_present": a hand/arm reaches over the playable squares in AFTER (touching or blocking pieces). Set "uci": null.
- NEVER assume the human placed the opponent's piece on the right square! Players frequently drop a piece on an adjacent file/rank (e.g. d6 instead of e6) or move the wrong piece.
- MANDATORY VERIFICATION STEPS:
  0. HAND CHECK: If a hand/arm reaches over playable squares in AFTER, return "verdict": "hand_present", "handPresent": true, "uci": null. (Ignore a tiny fingertip off the board rim if all 64 squares are completely clear.)
  1. VISUAL UNCHANGED CHECK: Compare BEFORE vs AFTER directly. If every piece is standing on the exact same square in BEFORE and AFTER (only lighting/shadow differences), you MUST return "verdict": "unchanged" with "uci": null!
  2. STALE BEFORE CHECK: If BEFORE itself visibly contradicts the BEFORE expected FEN (e.g. an earlier move is missing from BEFORE), inspect AFTER directly against the expected position after "${ctx.pendingOpponentMove}": do NOT invent a phantom reply UCI based on stale BEFORE differences — confirm "matched_opponent_move" ("uci": "${oppUci}") if AFTER matches the expected post-opponent position, or return "mismatch" if AFTER itself is out of sync.
  3. EXACT ORIGIN & DESTINATION BASE CHECK (CRITICAL ANTI-PARALLAX & FOREGROUND OCCLUSION): Verify the opponent piece visibly vacated its exact "from" square and trace down to the flat board plane inside its exact "to" blue grid cell to confirm the piece's circular BASE is standing INSIDE that square (not on an adjacent square where a tall piece leans!). For castling, verify BOTH king and rook. FOREGROUND OCCLUSION EXCEPTION: on shallow camera angles, a short piece (such as a pawn) landing directly behind a strictly taller foreground piece (knight, bishop, queen, or king) along the camera sightline may be partially or mostly hidden behind that foreground piece — if the opponent's "from" square clearly emptied, the foreground piece blocks the view into "to" (or a dark/light top edge peeks out behind it), AND no misplaced piece appeared on any wrong square, treat "${ctx.pendingOpponentMove}" as executed rather than falsely claiming "to" is empty! Otherwise, if the piece landed on a wrong square or an unobstructed "to" square is clearly empty, return "verdict": "mismatch".
  4. STRICT COMBO CHECK: Scan all player pieces between BEFORE and AFTER. Only return "matched_opponent_and_player_move" if a player piece unmistakably vacated its "from" square AND its circular BASE is visibly standing on a legal reply "to" square in AFTER. Never force an out-of-sync move onto a wrong legal move.
- CAMERA/GRID SHIFT CHECK: If the calibrated blue grid overlay in AFTER has visibly shifted off the physical chessboard squares (camera or board moved), include "camera_shifted" in "issues" and set "verdict": "unchanged", "uci": null.
- For sliding pieces (Rook, Queen, Bishop), trace the ENTIRE line from the vacated origin square to locate the exact blue grid cell containing the piece's circular BASE in AFTER — never confuse a leaning spire/crown for the piece's base.`;
    }

    const movesList =
      ctx.legalMoves && ctx.legalMoves.length > 0
        ? `\n- Legal moves available from BEFORE position (format "uci (SAN)"): ${ctx.legalMoves.join(', ')}`
        : '';

    return `Task: Identify which single legal move (if any) was just played on the physical board between BEFORE and AFTER.
${splitDesc}
${leanGuidance}${hintBlock}${movesList}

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
  * "mismatch": an illegal move, multiple pieces moved, or half-completed castling occurred. Set "uci": null and explain concisely in "suggestedHint" using plain English piece names (e.g. "white pawn", "black knight" — NEVER raw codes like "wP" or "bN").
  * "hand_present": a hand/arm is currently blocking or touching pieces on the board in AFTER. Set "uci": null.
- MANDATORY VERIFICATION STEPS:
  0. HAND CHECK: If a hand/arm is over playable squares blocking or touching pieces in AFTER, return "verdict": "hand_present", "handPresent": true, "uci": null.
  1. STRICT UNCHANGED CHECK (CRITICAL): Compare BEFORE and AFTER pixel-by-pixel visually! Do NOT assume a move happened just because you were called — lighting/shadow shifts frequently trigger false checks. If every piece is standing on the exact same square in BEFORE and AFTER, you MUST return "verdict": "unchanged" with "uci": null!
  2. ORIGIN CHECK: Inspect the candidate move's exact "from" square in BEFORE vs AFTER. The piece on "from" in BEFORE MUST be visibly GONE in AFTER! If the same piece is still sitting on "from" in AFTER, eliminate that candidate immediately!
  3. DESTINATION BASE CHECK (ANTI-PARALLAX): Locate the circular BASE (where the piece touches the flat board surface, NEVER its leaning top/mitre/head!) of the newly arrived piece in AFTER, and confirm that base was NOT there in BEFORE! (Exception: if a pawn lands directly behind a strictly taller foreground piece along the camera sightline and its origin clearly vacated with no piece appearing elsewhere, do not reject it solely because the foreground piece blocks the pawn's base.)
  4. PIECE TYPE & ILLEGAL MOVE CHECK: Confirm the piece silhouette matches the UCI move; if a piece visibly moved to a square NOT in the legal moves list (e.g., pawn pushed 2 squares illegally from rank 6 to rank 4), return "verdict": "mismatch", "uci": null.
- CAMERA/GRID SHIFT CHECK: If the calibrated blue grid overlay in AFTER has visibly shifted off the physical chessboard squares (camera or board moved), include "camera_shifted" in "issues" and set "verdict": "unchanged", "uci": null.
- CRITICAL FOR SLIDING PIECES (Rook, Queen, Bishop) ON OBLIQUE VIEWS: Trace the ENTIRE rank, file, or diagonal from the vacated origin square all the way to the far edge of the board in AFTER, explicitly checking closer squares are EMPTY before choosing a destination.`;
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
