/**
 * Which picked file the page is waiting for. Files are read in the CSV worker
 * and can finish in any order, so a read that a later choice has replaced
 * yields nothing. The worker holds on to the file on screen until the page says
 * another has taken its place.
 */
export function createUploads(ask) {
  let picks = 0;
  return {
    /** Anything still being read is no longer wanted. */
    cancel() { picks += 1; },
    /** The page now shows the file stored under this handle, so older ones
     * can be dropped. */
    adopt(stored) { return ask({ keep: stored }); },
    /** The file's columns and the handle its rows are stored under, or null
     * when it has been replaced, whether it could be read or not. */
    async read(file) {
      picks += 1;
      const pick = picks;
      try {
        const { id, columns } = await ask({ file });
        if (pick !== picks) { await ask({ discard: id }); return null; }
        return { columns, stored: id };
      } catch (error) {
        if (pick !== picks) return null;
        throw error;
      }
    },
  };
}
