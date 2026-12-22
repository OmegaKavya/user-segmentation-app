/**
 * Which picked file the page is waiting for. Files are read in the CSV worker
 * and can finish in any order, so a read that a later choice has replaced
 * yields nothing, and the worker is told which parsed file to hold on to.
 */
export function createUploads(ask) {
  let picks = 0;
  return {
    /** Anything still being read is no longer wanted. */
    cancel() { picks += 1; },
    /** The file's columns and the handle its rows are stored under, or null
     * when it has been replaced, whether it could be read or not. */
    async read(file) {
      picks += 1;
      const pick = picks;
      try {
        const { id, columns } = await ask({ file });
        if (pick !== picks) { await ask({ discard: id }); return null; }
        await ask({ keep: id });
        return pick === picks ? { columns, stored: id } : null;
      } catch (error) {
        if (pick !== picks) return null;
        throw error;
      }
    },
  };
}
