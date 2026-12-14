//! Low-level `DeviceSQL` 4,096-byte page framing, file header, table directory,
//! cycle-safe page-chain reader, and high-speed contiguous in-RAM page builder.

use crate::{FormatError, Result};

/// Standard `DeviceSQL` page size in bytes (`0x1000`).
pub const PDB_PAGE_SIZE: usize = 4096;

/// Standard `DeviceSQL` page header size in bytes (`0x28`).
pub const PDB_PAGE_HEADER_SIZE: usize = 40;

/// File header fixed prefix length before the table directory (`0x1c`).
pub const PDB_FILE_HEADER_SIZE: usize = 28;

/// Byte size of one table directory entry (`{type, empty_candidate, first_page, last_page}`).
pub const PDB_TABLE_DIR_ENTRY_SIZE: usize = 16;

/// Maximum rows indexed by one 36-byte row-group footer entry.
pub const PDB_ROWS_PER_GROUP: usize = 16;

/// Byte size of a full 16-row footer group (`16 * 2` offsets + `4` flag bytes).
pub const PDB_ROW_GROUP_SIZE: usize = 36;

/// `page_flags` bit indicating an index / non-data page (`0x40`).
pub const PDB_PAGE_FLAG_INDEX: u8 = 0x40;

/// Standard `page_flags` byte for a freshly written `DeviceSQL` data page (`0x24`).
pub const PDB_PAGE_FLAGS_DATA: u8 = 0x24;

/// Standard `page_flags` byte for a `DeviceSQL` index page (`0x64`).
pub const PDB_PAGE_FLAGS_INDEX: u8 = 0x64;

/// Maximum valid row size that can fit on a single 4,096-byte page (`4096 - 40 - 6 = 4050`).
pub const PDB_MAX_SINGLE_ROW_BYTES: usize = PDB_PAGE_SIZE - PDB_PAGE_HEADER_SIZE - 6;

/// Sentinel value in `num_rows_large` / index pages meaning "unused" (`0x1FFF`).
const UNUSED_ROW_COUNT_SENTINEL: u16 = 0x1FFF;
/// Number of `u32` slots in a standard index page (`0x03EC` = 1004).
const INDEX_PAGE_SLOT_COUNT: usize = 0x03EC;
/// Empty index-page entry marker (`0x1FFF_FFF8`).
const INDEX_PAGE_EMPTY_ENTRY: u32 = 0x1FFF_FFF8;

/// Parsed Page 0 header of a `DeviceSQL` `.pdb` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdbFileHeader {
    /// Page size in bytes (always `4096` for Pioneer `DeviceSQL`).
    pub len_page: u32,
    /// Number of table entries in the directory (`20` for `export.pdb`, `9` for `exportExt.pdb`).
    pub num_tables: u32,
    /// Next unallocated page index hint.
    pub next_unused_page: u32,
    /// Unknown constant field at `0x10` (observed `1`).
    pub unknown_10: u32,
    /// Database update sequence counter at `0x14`.
    pub sequence: u32,
    /// Table directory entries (`len == num_tables`).
    pub tables: Vec<PdbTablePointer>,
}

/// One 16-byte entry in Page 0's table directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdbTablePointer {
    /// Numeric table type (`0..=19` for `export.pdb`, `0..=8` for `exportExt.pdb`).
    pub table_type: u32,
    /// Candidate page index for future empty page allocation.
    pub empty_candidate: u32,
    /// First page index in the table's linked list (typically the index page).
    pub first_page: u32,
    /// Last page index in the table's linked list.
    pub last_page: u32,
}

/// Parsed 40-byte header of a `DeviceSQL` page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PdbPageHeader {
    /// Zero-based page index within the file.
    pub page_index: u32,
    /// Owning table type ID.
    pub table_type: u32,
    /// Next page index in the table's singly-linked chain.
    pub next_page: u32,
    /// Page modification sequence number.
    pub sequence: u32,
    /// Small row-slot count (bits `0..13` of `0x18..0x1b`).
    pub num_rows_small: u16,
    /// Active/present row count (bits `13..24` of `0x18..0x1b`).
    pub num_present_rows: u16,
    /// Page flags (`(page_flags & 0x40) != 0` indicates an index page).
    pub page_flags: u8,
    /// Remaining free bytes between row heap and row-index footer.
    pub free_size: u16,
    /// Used row-heap bytes starting from `0x28`.
    pub used_size: u16,
    /// Large row-slot count at `0x22` (overrides `num_rows_small` when `> num_rows_small && != 0x1fff`).
    pub num_rows_large: u16,
}

impl PdbPageHeader {
    /// Returns `true` if this page carries row data (not an index page).
    #[must_use]
    pub const fn is_data_page(self) -> bool {
        (self.page_flags & PDB_PAGE_FLAG_INDEX) == 0
    }

    /// Effective number of row slots in this data page's row-index footer.
    #[must_use]
    pub const fn num_row_slots(self) -> usize {
        if self.num_rows_large > self.num_rows_small
            && self.num_rows_large != UNUSED_ROW_COUNT_SENTINEL
        {
            self.num_rows_large as usize
        } else {
            self.num_rows_small as usize
        }
    }
}

/// A single active row slice located on a `DeviceSQL` data page.
#[derive(Debug, Clone, Copy)]
pub struct PageRowRef<'a> {
    /// Raw 4,096-byte page slice containing this row.
    pub page: &'a [u8],
    /// Absolute byte offset of the row start within `page` (`>= 0x28`).
    pub start: usize,
    /// Exclusive upper-bound byte offset within `page` (bounded by next row offset or heap end).
    pub end: usize,
}

impl<'a> PageRowRef<'a> {
    /// Returns the row's bounded slice `&page[start..end]`.
    #[must_use]
    pub fn slice(self) -> &'a [u8] {
        &self.page[self.start..self.end]
    }
}

/// Parses the Page 0 file header and table directory of a `DeviceSQL` `.pdb` buffer.
///
/// # Errors
/// Returns [`FormatError`] if truncated, page size is invalid, or table directory exceeds page 0.
pub fn parse_file_header(data: &[u8]) -> Result<PdbFileHeader> {
    const CTX: &str = "PDB file header";
    if data.len() < PDB_FILE_HEADER_SIZE {
        return Err(FormatError::UnexpectedEof {
            context: CTX,
            expected: PDB_FILE_HEADER_SIZE,
            actual: data.len(),
        });
    }
    let reserved0 = read_u32_le(data, 0x00, CTX)?;
    if reserved0 != 0 {
        return Err(FormatError::InvalidField {
            context: CTX,
            detail: format!("expected zero at offset 0x00, got 0x{reserved0:08X}"),
        });
    }
    let len_page = read_u32_le(data, 0x04, CTX)?;
    if len_page as usize != PDB_PAGE_SIZE {
        return Err(FormatError::InvalidLength {
            tag: "PDB len_page",
            length: len_page,
        });
    }
    let num_tables = read_u32_le(data, 0x08, CTX)?;
    let next_unused_page = read_u32_le(data, 0x0c, CTX)?;
    let unknown_10 = read_u32_le(data, 0x10, CTX)?;
    let sequence = read_u32_le(data, 0x14, CTX)?;

    let dir_bytes = (num_tables as usize)
        .checked_mul(PDB_TABLE_DIR_ENTRY_SIZE)
        .and_then(|n| n.checked_add(PDB_FILE_HEADER_SIZE))
        .ok_or(FormatError::InvalidLength {
            tag: "PDB num_tables",
            length: num_tables,
        })?;
    if dir_bytes > PDB_PAGE_SIZE {
        return Err(FormatError::InvalidLength {
            tag: "PDB num_tables",
            length: num_tables,
        });
    }
    if data.len() < dir_bytes {
        return Err(FormatError::UnexpectedEof {
            context: CTX,
            expected: dir_bytes,
            actual: data.len(),
        });
    }

    let mut tables = Vec::with_capacity(num_tables as usize);
    for i in 0..(num_tables as usize) {
        let base = PDB_FILE_HEADER_SIZE + i * PDB_TABLE_DIR_ENTRY_SIZE;
        tables.push(PdbTablePointer {
            table_type: read_u32_le(data, base, CTX)?,
            empty_candidate: read_u32_le(data, base + 4, CTX)?,
            first_page: read_u32_le(data, base + 8, CTX)?,
            last_page: read_u32_le(data, base + 12, CTX)?,
        });
    }

    Ok(PdbFileHeader {
        len_page,
        num_tables,
        next_unused_page,
        unknown_10,
        sequence,
        tables,
    })
}

/// Parses a 40-byte page header from a 4,096-byte page slice.
///
/// # Errors
/// Returns [`FormatError::UnexpectedEof`] if `page.len() < 40`.
pub fn parse_page_header(page: &[u8]) -> Result<PdbPageHeader> {
    const CTX: &str = "PDB page header";
    if page.len() < PDB_PAGE_HEADER_SIZE {
        return Err(FormatError::UnexpectedEof {
            context: CTX,
            expected: PDB_PAGE_HEADER_SIZE,
            actual: page.len(),
        });
    }
    let page_index = read_u32_le(page, 0x04, CTX)?;
    let table_type = read_u32_le(page, 0x08, CTX)?;
    let next_page = read_u32_le(page, 0x0c, CTX)?;
    let sequence = read_u32_le(page, 0x10, CTX)?;
    let packed =
        u32::from(page[0x18]) | (u32::from(page[0x19]) << 8) | (u32::from(page[0x1a]) << 16);
    #[allow(clippy::cast_possible_truncation)]
    let num_rows_small = (packed & 0x1FFF) as u16;
    #[allow(clippy::cast_possible_truncation)]
    let num_present_rows = ((packed >> 13) & 0x07FF) as u16;
    let page_flags = page[0x1b];
    let free_size = read_u16_le(page, 0x1c, CTX)?;
    let used_size = read_u16_le(page, 0x1e, CTX)?;
    let num_rows_large = read_u16_le(page, 0x22, CTX)?;

    Ok(PdbPageHeader {
        page_index,
        table_type,
        next_page,
        sequence,
        num_rows_small,
        num_present_rows,
        page_flags,
        free_size,
        used_size,
        num_rows_large,
    })
}

/// Walks a table's singly-linked page chain with cycle protection, invoking `visitor` for every
/// active (present) row across all data pages.
///
/// # Errors
/// Returns [`FormatError`] if any referenced page or row offset is out of bounds or malformed.
pub fn visit_table_rows<'a, F>(data: &'a [u8], table: PdbTablePointer, mut visitor: F) -> Result<()>
where
    F: FnMut(PageRowRef<'a>) -> Result<()>,
{
    let total_pages = data.len() / PDB_PAGE_SIZE;
    if total_pages == 0 || table.first_page == 0 {
        return Ok(());
    }

    let mut visited = vec![false; total_pages];
    let mut cur = table.first_page;
    let mut active_offsets: Vec<usize> = Vec::new();
    let mut all_sorted_offsets: Vec<usize> = Vec::new();

    while cur != 0 {
        let cur_idx = cur as usize;
        if cur_idx >= total_pages {
            break;
        }
        if visited[cur_idx] {
            return Err(FormatError::InvalidField {
                context: "PDB page chain",
                detail: format!(
                    "cycle detected at page {cur_idx} in table {}",
                    table.table_type
                ),
            });
        }
        visited[cur_idx] = true;

        let page_start = cur_idx * PDB_PAGE_SIZE;
        let page = &data[page_start..page_start + PDB_PAGE_SIZE];
        let hdr = parse_page_header(page)?;

        if hdr.is_data_page() {
            let num_rows = hdr.num_row_slots();
            let num_groups = num_rows.div_ceil(PDB_ROWS_PER_GROUP);
            let max_groups = (PDB_PAGE_SIZE - PDB_PAGE_HEADER_SIZE) / PDB_ROW_GROUP_SIZE;
            if num_groups > max_groups {
                return Err(FormatError::InvalidLength {
                    tag: "PDB page row groups",
                    length: u32::try_from(num_rows).unwrap_or(u32::MAX),
                });
            }

            let heap_limit = PDB_PAGE_HEADER_SIZE
                .saturating_add(usize::from(hdr.used_size))
                .min(PDB_PAGE_SIZE);

            active_offsets.clear();
            all_sorted_offsets.clear();

            for g in 0..num_groups {
                let g_end = PDB_PAGE_SIZE - g * PDB_ROW_GROUP_SIZE;
                if g_end < PDB_PAGE_HEADER_SIZE + 4 {
                    return Err(FormatError::InvalidLength {
                        tag: "PDB row group",
                        length: u32::try_from(g).unwrap_or(u32::MAX),
                    });
                }
                let present_flags = read_u16_le(page, g_end - 4, "PDB row group flags")?;
                let rows_in_group = PDB_ROWS_PER_GROUP.min(num_rows - g * PDB_ROWS_PER_GROUP);

                for r in 0..rows_in_group {
                    let ofs_pos =
                        g_end
                            .checked_sub(6 + 2 * r)
                            .ok_or(FormatError::InvalidLength {
                                tag: "PDB row offset",
                                length: u32::try_from(r).unwrap_or(u32::MAX),
                            })?;
                    if ofs_pos < PDB_PAGE_HEADER_SIZE {
                        return Err(FormatError::InvalidLength {
                            tag: "PDB row offset",
                            length: u32::try_from(r).unwrap_or(u32::MAX),
                        });
                    }
                    let rel_ofs = usize::from(read_u16_le(page, ofs_pos, "PDB row offset")?);
                    let abs_ofs = PDB_PAGE_HEADER_SIZE.saturating_add(rel_ofs);
                    if abs_ofs < PDB_PAGE_SIZE {
                        all_sorted_offsets.push(abs_ofs);
                    }
                    if (present_flags & (1_u16 << r)) != 0 {
                        if abs_ofs >= PDB_PAGE_SIZE {
                            return Err(FormatError::InvalidLength {
                                tag: "PDB row offset",
                                length: u32::try_from(rel_ofs).unwrap_or(u32::MAX),
                            });
                        }
                        active_offsets.push(abs_ofs);
                    }
                }
            }

            all_sorted_offsets.push(heap_limit.max(PDB_PAGE_HEADER_SIZE));
            all_sorted_offsets.sort_unstable();
            all_sorted_offsets.dedup();

            for &start in &active_offsets {
                let next_bound = all_sorted_offsets
                    .iter()
                    .copied()
                    .find(|&pos| pos > start)
                    .unwrap_or(PDB_PAGE_SIZE);
                let end = next_bound.max(start).min(PDB_PAGE_SIZE);
                visitor(PageRowRef { page, start, end })?;
            }
        }

        if cur == table.last_page {
            break;
        }
        cur = hdr.next_page;
    }

    Ok(())
}

/// High-speed contiguous in-RAM `DeviceSQL` page builder.
///
/// Writes page 0 (file header + table directory), each table's index page (`0x64`), and densely
/// packed 4,096-byte data pages (`0x24`) into a single pre-allocated `Vec<u8>` with reusable row
/// scratch buffers and zero per-row heap allocations.
#[derive(Debug)]
pub struct PdbPageBuilder {
    buf: Vec<u8>,
    num_tables: u32,
    sequence: u32,
    next_page_index: u32,
    table_dirs: Vec<PdbTablePointer>,
    row_scratch: Vec<u8>,
    row_offsets: Vec<u16>,
}

impl PdbPageBuilder {
    /// Creates a new builder sized for `num_tables` tables and an estimated `estimated_data_pages`
    /// data pages (pre-allocating the contiguous output `Vec<u8>` up front).
    #[must_use]
    pub fn with_capacity(num_tables: u32, sequence: u32, estimated_data_pages: usize) -> Self {
        let total_est_pages = 1 + (num_tables as usize) + estimated_data_pages;
        let mut buf = Vec::with_capacity(total_est_pages * PDB_PAGE_SIZE);
        // Reserve Page 0 (file header + table directory), populated on `finish()`.
        buf.resize(PDB_PAGE_SIZE, 0);

        Self {
            buf,
            num_tables,
            sequence,
            next_page_index: 1,
            table_dirs: Vec::with_capacity(num_tables as usize),
            row_scratch: Vec::with_capacity(1024),
            row_offsets: Vec::with_capacity(256),
        }
    }

    /// Writes a complete table (`table_type`) by iterating over `rows` and serializing each item
    /// with `encode_row` into the reusable scratch buffer.
    ///
    /// When `patch_index_shift` is `true`, bytes `[2..4]` of every serialized row are patched to
    /// `(row_idx_in_page as u16).wrapping_mul(0x20)` upon placement onto its data page.
    ///
    /// # Errors
    /// Returns [`FormatError`] if `encode_row` fails or a single row exceeds [`PDB_MAX_SINGLE_ROW_BYTES`].
    pub fn write_table<T, F>(
        &mut self,
        table_type: u32,
        patch_index_shift: bool,
        rows: &[T],
        mut encode_row: F,
    ) -> Result<()>
    where
        F: FnMut(&T, &mut Vec<u8>) -> Result<()>,
    {
        // 1. Allocate the table's index page (`first_page`).
        let first_page = self.alloc_zero_page();
        let index_page_offset = (first_page as usize) * PDB_PAGE_SIZE;
        init_index_page(
            &mut self.buf[index_page_offset..index_page_offset + PDB_PAGE_SIZE],
            first_page,
            table_type,
            self.sequence,
        );

        if rows.is_empty() {
            self.table_dirs.push(PdbTablePointer {
                table_type,
                empty_candidate: 0, // patched in `finish()`
                first_page,
                last_page: first_page,
            });
            return Ok(());
        }

        // 2. Allocate the first data page and link the index page to it.
        let mut cur_page_idx = self.alloc_zero_page();
        patch_index_page_next(
            &mut self.buf[index_page_offset..index_page_offset + PDB_PAGE_SIZE],
            cur_page_idx,
        );
        let mut cur_page_ofs = (cur_page_idx as usize) * PDB_PAGE_SIZE;
        let mut heap_used: usize = 0;
        self.row_offsets.clear();

        for row in rows {
            self.row_scratch.clear();
            encode_row(row, &mut self.row_scratch)?;
            // Pad every row to a 4-byte boundary on the page heap.
            let rem = self.row_scratch.len() & 3;
            if rem != 0 {
                self.row_scratch
                    .resize(self.row_scratch.len() + (4 - rem), 0);
            }

            let row_len = self.row_scratch.len();
            if row_len > PDB_MAX_SINGLE_ROW_BYTES {
                return Err(FormatError::InvalidLength {
                    tag: "PDB row",
                    length: u32::try_from(row_len).unwrap_or(u32::MAX),
                });
            }

            let next_count = self.row_offsets.len() + 1;
            let next_footer = footer_byte_len(next_count);
            if PDB_PAGE_HEADER_SIZE + heap_used + row_len + next_footer > PDB_PAGE_SIZE {
                // Flush current data page and allocate a fresh chained data page.
                let new_page_idx = self.alloc_zero_page();
                finalize_data_page(
                    &mut self.buf[cur_page_ofs..cur_page_ofs + PDB_PAGE_SIZE],
                    cur_page_idx,
                    table_type,
                    new_page_idx,
                    self.sequence,
                    heap_used,
                    &self.row_offsets,
                );
                cur_page_idx = new_page_idx;
                cur_page_ofs = (cur_page_idx as usize) * PDB_PAGE_SIZE;
                heap_used = 0;
                self.row_offsets.clear();
            }

            if patch_index_shift && self.row_scratch.len() >= 4 {
                #[allow(clippy::cast_possible_truncation)]
                let shift = (self.row_offsets.len() as u16).wrapping_mul(0x20);
                self.row_scratch[2..4].copy_from_slice(&shift.to_le_bytes());
            }

            let dest = cur_page_ofs + PDB_PAGE_HEADER_SIZE + heap_used;
            self.buf[dest..dest + row_len].copy_from_slice(&self.row_scratch);
            #[allow(clippy::cast_possible_truncation)]
            self.row_offsets.push(heap_used as u16);
            heap_used += row_len;
        }

        // Finalize the table's last data page (its `next_page` is patched to `empty_candidate` in `finish()`).
        finalize_data_page(
            &mut self.buf[cur_page_ofs..cur_page_ofs + PDB_PAGE_SIZE],
            cur_page_idx,
            table_type,
            0,
            self.sequence,
            heap_used,
            &self.row_offsets,
        );

        self.table_dirs.push(PdbTablePointer {
            table_type,
            empty_candidate: 0,
            first_page,
            last_page: cur_page_idx,
        });
        Ok(())
    }

    /// Finalizes Page 0 (file header + table directory) and patches each table's `empty_candidate`
    /// pointer, returning the complete contiguous `DeviceSQL` `.pdb` byte buffer.
    #[must_use]
    pub fn finish(mut self) -> Vec<u8> {
        let total_pages = self.next_page_index;
        let num_dirs = u32::try_from(self.table_dirs.len()).unwrap_or(self.num_tables);
        let next_unused_page = total_pages.saturating_add(num_dirs);

        // Assign distinct virtual empty_candidate indices past EOF and link each table's last_page.
        for (i, dir) in self.table_dirs.iter_mut().enumerate() {
            let empty_cand = total_pages.saturating_add(u32::try_from(i).unwrap_or(0));
            dir.empty_candidate = empty_cand;

            let last_ofs = (dir.last_page as usize) * PDB_PAGE_SIZE;
            self.buf[last_ofs + 0x0c..last_ofs + 0x10].copy_from_slice(&empty_cand.to_le_bytes());
            if dir.first_page == dir.last_page {
                // Index-only empty table: also mirror next_page at index-page body `+0x2c`.
                self.buf[last_ofs + 0x2c..last_ofs + 0x30]
                    .copy_from_slice(&empty_cand.to_le_bytes());
            }
        }

        // Write Page 0 file header.
        let page0 = &mut self.buf[0..PDB_PAGE_SIZE];
        page0[0x00..0x04].copy_from_slice(&0_u32.to_le_bytes());
        #[allow(clippy::cast_possible_truncation)]
        let len_page_u32 = PDB_PAGE_SIZE as u32;
        page0[0x04..0x08].copy_from_slice(&len_page_u32.to_le_bytes());
        page0[0x08..0x0c].copy_from_slice(&num_dirs.to_le_bytes());
        page0[0x0c..0x10].copy_from_slice(&next_unused_page.to_le_bytes());
        page0[0x10..0x14].copy_from_slice(&1_u32.to_le_bytes());
        page0[0x14..0x18].copy_from_slice(&self.sequence.to_le_bytes());
        page0[0x18..0x1c].copy_from_slice(&0_u32.to_le_bytes());

        for (i, dir) in self.table_dirs.iter().enumerate() {
            let base = PDB_FILE_HEADER_SIZE + i * PDB_TABLE_DIR_ENTRY_SIZE;
            page0[base..base + 4].copy_from_slice(&dir.table_type.to_le_bytes());
            page0[base + 4..base + 8].copy_from_slice(&dir.empty_candidate.to_le_bytes());
            page0[base + 8..base + 12].copy_from_slice(&dir.first_page.to_le_bytes());
            page0[base + 12..base + 16].copy_from_slice(&dir.last_page.to_le_bytes());
        }

        self.buf
    }

    #[inline]
    fn alloc_zero_page(&mut self) -> u32 {
        let idx = self.next_page_index;
        self.next_page_index = self.next_page_index.saturating_add(1);
        self.buf.resize(self.buf.len() + PDB_PAGE_SIZE, 0);
        idx
    }
}

/// Computes the exact row-index footer size in bytes for `num_rows` rows on a data page.
///
/// Full 16-row groups occupy 36 bytes (`32 + 4`); the final partial group occupies `2 * rem + 4`
/// bytes, matching rekordbox's exact `free_size + used_size + footer + 40 == 4096` accounting.
#[inline]
#[must_use]
pub const fn footer_byte_len(num_rows: usize) -> usize {
    if num_rows == 0 {
        0
    } else {
        let num_groups = num_rows.div_ceil(PDB_ROWS_PER_GROUP);
        num_groups * 4 + num_rows * 2
    }
}

fn init_index_page(page: &mut [u8], page_index: u32, table_type: u32, sequence: u32) {
    page[0x00..0x04].copy_from_slice(&0_u32.to_le_bytes());
    page[0x04..0x08].copy_from_slice(&page_index.to_le_bytes());
    page[0x08..0x0c].copy_from_slice(&table_type.to_le_bytes());
    page[0x0c..0x10].copy_from_slice(&0_u32.to_le_bytes()); // patched once data page / empty_cand known
    page[0x10..0x14].copy_from_slice(&sequence.to_le_bytes());
    page[0x14..0x18].copy_from_slice(&0_u32.to_le_bytes());
    page[0x18..0x1b].copy_from_slice(&[0, 0, 0]);
    page[0x1b] = PDB_PAGE_FLAGS_INDEX;
    page[0x1c..0x1e].copy_from_slice(&0_u16.to_le_bytes()); // free_size
    page[0x1e..0x20].copy_from_slice(&0_u16.to_le_bytes()); // used_size
    page[0x20..0x22].copy_from_slice(&UNUSED_ROW_COUNT_SENTINEL.to_le_bytes());
    page[0x22..0x24].copy_from_slice(&UNUSED_ROW_COUNT_SENTINEL.to_le_bytes());
    #[allow(clippy::cast_possible_truncation)]
    let slot_count_u16 = INDEX_PAGE_SLOT_COUNT as u16;
    page[0x24..0x26].copy_from_slice(&slot_count_u16.to_le_bytes());
    page[0x26..0x28].copy_from_slice(&0_u16.to_le_bytes());

    // Standard empty index-page body matching Pioneer rekordbox (`0x28..0xfec`).
    page[0x28..0x2c].copy_from_slice(&page_index.to_le_bytes());
    page[0x2c..0x30].copy_from_slice(&0_u32.to_le_bytes());
    page[0x30..0x34].copy_from_slice(&0x03FF_FFFF_u32.to_le_bytes());
    page[0x34..0x38].copy_from_slice(&0_u32.to_le_bytes());
    page[0x38..0x3a].copy_from_slice(&0_u16.to_le_bytes());
    page[0x3a..0x3c].copy_from_slice(&UNUSED_ROW_COUNT_SENTINEL.to_le_bytes());

    let empty_entry = INDEX_PAGE_EMPTY_ENTRY.to_le_bytes();
    for slot in 0..INDEX_PAGE_SLOT_COUNT {
        let ofs = 0x3c + slot * 4;
        page[ofs..ofs + 4].copy_from_slice(&empty_entry);
    }
}

fn patch_index_page_next(page: &mut [u8], next_page: u32) {
    let bytes = next_page.to_le_bytes();
    page[0x0c..0x10].copy_from_slice(&bytes);
    page[0x2c..0x30].copy_from_slice(&bytes);
}

fn finalize_data_page(
    page: &mut [u8],
    page_index: u32,
    table_type: u32,
    next_page: u32,
    sequence: u32,
    heap_used: usize,
    row_offsets: &[u16],
) {
    let num_rows = row_offsets.len();
    let footer_len = footer_byte_len(num_rows);
    let free_size = PDB_PAGE_SIZE
        .saturating_sub(PDB_PAGE_HEADER_SIZE)
        .saturating_sub(heap_used)
        .saturating_sub(footer_len);

    // Pack `num_rows_small` (bits 0..13) and `num_present_rows` (bits 13..24).
    #[allow(clippy::cast_possible_truncation)]
    let n_u32 = num_rows as u32;
    let packed = (n_u32 & 0x1FFF) | ((n_u32 & 0x07FF) << 13);
    let packed_bytes = packed.to_le_bytes();

    page[0x00..0x04].copy_from_slice(&0_u32.to_le_bytes());
    page[0x04..0x08].copy_from_slice(&page_index.to_le_bytes());
    page[0x08..0x0c].copy_from_slice(&table_type.to_le_bytes());
    page[0x0c..0x10].copy_from_slice(&next_page.to_le_bytes());
    page[0x10..0x14].copy_from_slice(&sequence.to_le_bytes());
    page[0x14..0x18].copy_from_slice(&0_u32.to_le_bytes());
    page[0x18] = packed_bytes[0];
    page[0x19] = packed_bytes[1];
    page[0x1a] = packed_bytes[2];
    page[0x1b] = PDB_PAGE_FLAGS_DATA;
    #[allow(clippy::cast_possible_truncation)]
    let free_u16 = free_size as u16;
    #[allow(clippy::cast_possible_truncation)]
    let used_u16 = heap_used as u16;
    page[0x1c..0x1e].copy_from_slice(&free_u16.to_le_bytes());
    page[0x1e..0x20].copy_from_slice(&used_u16.to_le_bytes());
    page[0x20..0x22].copy_from_slice(&1_u16.to_le_bytes());
    page[0x22..0x24].copy_from_slice(&0_u16.to_le_bytes()); // num_rows_large (unused since <= 0x1fff)
    page[0x24..0x26].copy_from_slice(&0_u16.to_le_bytes());
    page[0x26..0x28].copy_from_slice(&0_u16.to_le_bytes());

    // Emit downward-growing 36-byte row groups starting from offset 4096.
    let num_groups = num_rows.div_ceil(PDB_ROWS_PER_GROUP);
    for g in 0..num_groups {
        let g_end = PDB_PAGE_SIZE - g * PDB_ROW_GROUP_SIZE;
        let base_row = g * PDB_ROWS_PER_GROUP;
        let count = PDB_ROWS_PER_GROUP.min(num_rows - base_row);
        let present_flags: u16 = if count == 16 {
            0xFFFF
        } else {
            (1_u16 << count) - 1
        };
        page[g_end - 4..g_end - 2].copy_from_slice(&present_flags.to_le_bytes());
        page[g_end - 2..g_end].copy_from_slice(&0_u16.to_le_bytes());

        for r in 0..count {
            let ofs_pos = g_end - 6 - 2 * r;
            page[ofs_pos..ofs_pos + 2].copy_from_slice(&row_offsets[base_row + r].to_le_bytes());
        }
    }
}

#[inline]
pub(crate) fn read_u16_le(buf: &[u8], offset: usize, context: &'static str) -> Result<u16> {
    let end = offset.saturating_add(2);
    let slice = buf.get(offset..end).ok_or(FormatError::UnexpectedEof {
        context,
        expected: end,
        actual: buf.len(),
    })?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

#[inline]
pub(crate) fn read_u32_le(buf: &[u8], offset: usize, context: &'static str) -> Result<u32> {
    let end = offset.saturating_add(4);
    let slice = buf.get(offset..end).ok_or(FormatError::UnexpectedEof {
        context,
        expected: end,
        actual: buf.len(),
    })?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}
