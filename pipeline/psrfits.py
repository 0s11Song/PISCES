"""Shared FITS table handling for search-mode observations."""


def psrfits_subint(hdus):
    """Return the SUBINT table with packed DATA bits mapped at their on-disk width."""
    subint = hdus['SUBINT']
    header = subint.header
    for col in range(1, header['TFIELDS'] + 1):
        if header.get(f'TTYPE{col}', '').upper() == 'DATA' and header[f'TFORM{col}'].endswith('X'):
            # TDIM describes the unpacked bits. Astropy otherwise sizes the
            # mapped column as if each element in that shape occupied a byte.
            header.remove(f'TDIM{col}', ignore_missing=True)
            break
    return subint
