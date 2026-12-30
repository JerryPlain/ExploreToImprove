// Attempts as rows of 16 numbers: seven joints, two fingers, the nut's place and turn.
// A file holds, column after column, the differences to the row before (scripts/export_web_demo.py, pack).
import { bytes } from "./stage.js";

export const NUMBERS = 16;
export const version = new URL(import.meta.url).search; // the data goes with this file

export async function get(name) {
  const answer = await fetch(`demo/data/${name}${version}`);
  if (!answer.ok) throw new Error(`${name}: ${answer.status}`);
  return answer.json();
}

const files = new Map();
/** The attempts of one file, fetched once. `rows` says how many rows each of them has. */
export function attempts(name, rows, units) {
  if (!files.has(name)) files.set(name, bytes(`demo/data/${name}${version}`).then((buffer) => unpack(new Int16Array(buffer), rows, units)));
  return files.get(name);
}

function unpack(steps, rows, units) {
  const many = steps.length / NUMBERS;
  let first = 0;
  return rows.map((count) => {
    const path = new Float32Array(count * NUMBERS);
    for (let k = 0; k < NUMBERS; k++) {
      let at = 0;
      for (let row = 0; row < count; row++) {
        at = ((at + steps[k * many + first + row]) << 16) >> 16; // 16 bits, as they were written
        path[row * NUMBERS + k] = at / units[k];
      }
    }
    first += count;
    return path;
  });
}

export const lastRow = (path) => path.length / NUMBERS - 1;
