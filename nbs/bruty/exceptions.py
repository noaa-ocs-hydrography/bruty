from nbs_utils.points_utils import NBSFormatError

class BrutyError(Exception):
    pass


class BrutyFormatError(BrutyError, NBSFormatError):
    pass


class BrutyMissingScoreError(BrutyError):
    pass

class BrutyUnkownCRS(BrutyError):
    pass

class BrutyGeographicCRS(BrutyError):
    """Survey data is in a geographic (lat/lon) crs, which Bruty does not accept - it must be delivered in projected (e.g. UTM)"""
    pass

class UserCancelled(BrutyError):
    pass
