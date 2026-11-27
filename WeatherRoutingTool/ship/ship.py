import logging
from abc import ABC, abstractmethod

import numpy as np
import xarray as xr
from astropy import units as u

import WeatherRoutingTool.utils.formatting as form
from WeatherRoutingTool.ship.shipparams import ShipParams
from WeatherRoutingTool.ship.ship_config import ShipConfig

logger = logging.getLogger('WRT.ship')


# Boat: Main class for boats. Classes 'Tanker' and 'SailingBoat' derive from it
# Tanker: implements interface to mariPower package which is used for power estimation.

class Boat(ABC):
    """
    Base class representing a vessel used by the Weather Routing Tool.

    - Sub-classes (for example `MariPowerTanker`, `DirectPowerBoat` or `SailingBoat`) implement
        vessel-specific power and fuel estimation methods. This class provides shared
        functionality used by all boat types such as keeping basic ship parameters
        (draught, under-keel clearance), handling weather data access and helper
        methods for extracting weather fields from a NetCDF file.
    - Sub-classes should implement vessel-specific behaviour by overriding
        ``get_ship_parameters``. Individual methods are documented on the method
        itself.

    :param weather_path: Path to the NetCDF file that contains
        weather/oceanographic variables.
    :type weather_path: str
    :param under_keel_clearance: Minimum clearance below the hull as defined in
        the ship configuration.
    :type under_keel_clearance: astropy.units.Quantity
    :param draught_aft: Aft draught read from the ship configuration.
    :type draught_aft: astropy.units.Quantity
    :param draught_fore: Fore draught read from the ship configuration.
    :type draught_fore: astropy.units.Quantity
    :param time_min_max: Cached min/max time values available in the weather file.
    :type time_min_max: list
    :param lat_min_max: Cached min/max latitude values available in the weather file.
    :type lat_min_max: list
    :param lon_min_max: Cached min/max longitude values available in the weather file.
    :type lon_min_max: list
    """
    weather_path: str  # path to netCDF containing weather data

    def __init__(self, ship_config: ShipConfig):
        self.under_keel_clearance = ship_config.BOAT_UNDER_KEEL_CLEARANCE * u.meter
        self.draught_aft = ship_config.BOAT_DRAUGHT_AFT * u.meter
        self.draught_fore = ship_config.BOAT_DRAUGHT_FORE * u.meter
        self.weather_data = None

        self.time_min_max = [None, None]
        self.lat_min_max = [None, None]
        self.lon_min_max = [None, None]

    def get_weather_data(self):
        """Return the lazily opened weather dataset.

        The NetCDF data file referenced by ``self.weather_path`` is opened once
        and then reused across subsequent weather lookups to avoid repeatedly
        reopening the same dataset. The data is loaded into memory on first
        access so repeated selections do not keep hitting disk.

        :return: xarray dataset containing the weather fields used by the vessel.
        :rtype: xarray.Dataset
        """
        if self.weather_data is None:
            weather_data = xr.open_dataset(self.weather_path)
            self.weather_data = weather_data.load()
            weather_data.close()
        return self.weather_data

    def get_required_water_depth(self):
        """Return required water depth in metres.

        The required water depth is computed as the maximum of fore and aft
        draught plus the under-keel clearance.

        :return: required water depth in metres (float)
        :rtype: float
        """
        needs_water_depth = max(self.draught_aft, self.draught_fore) + self.under_keel_clearance
        return needs_water_depth.value

    @abstractmethod
    def get_ship_parameters(self, courses, lats, lons, time, speed, unique_coords=False) -> ShipParams:
        """Return `ShipParams` for the requested positions and times.

        Sub-classes must override this method to provide vessel-specific power,
        RPM and fuel estimations.

        :param courses: course angles for each routing segment (radians or degrees
            depending on caller conventions).
        :type courses: array-like
        :param lats: latitudes of start points for each routing segment.
        :type lats: array-like
        :param lons: longitudes of start points for each routing segment.
        :type lons: array-like
        :param time: start times for each routing segment (array of datetimes).
        :type time: array-like
        :param speed: speeds to evaluate at (one per segment).
        :type speed: array-like
        :param unique_coords: if True, the implementation may assume coordinates
            are unique and optimise lookups accordingly.
        :type unique_coords: bool
        :return: a `ShipParams` instance populated for each requested segment.
        :rtype: ShipParams
        """
        raise NotImplementedError()

    def print_init(self):
        """Log basic boat initialisation information.

        Implementations should use the project's logging/formatting helpers to
        print relevant initialisation values (e.g. fuel rate or geometry).
        """
        return None

    def evaluate_weather(self, ship_params, lats, lons, time):
        """Populate weather-related fields of a `ShipParams` object.

        This method reads the NetCDF file referenced by ``self.weather_path`` and
        interpolates (nearest) the required variables to the provided
        coordinates and times. All points are looked up at once for each
        variable. The populated fields on ``ship_params`` include
        wave height, wave period, wave direction, wind and current components,
        pressure, temperatures and salinity.

        :param ship_params: `ShipParams` instance to populate.
        :type ship_params: ShipParams
        :param lats: latitudes for the lookups.
        :type lats: array-like
        :param lons: longitudes for the lookups.
        :type lons: array-like
        :param time: times for the lookups (array-like, datetime-like objects).
        :type time: array-like
        :return: the same ``ship_params`` instance populated with weather fields.
        :rtype: ShipParams
        """
        weather_data = self.get_weather_data()

        if self.time_min_max == [None, None]:
            self.time_min_max = [weather_data['time'].min(), weather_data['time'].max()]
            self.lat_min_max = [weather_data['latitude'].min(), weather_data['latitude'].max()]
            self.lon_min_max = [weather_data['longitude'].min(), weather_data['longitude'].max()]

            # print('XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX')
            # print('Coverage of weather data: ')
            # print(f'time range: {self.time_min_max[0]} - {self.time_min_max[1]}')
            # print(f'latitude range: {self.lat_min_max[0]} - {self.lat_min_max[1]}')
            # print(f'longitude range: {self.lon_min_max[0]} - {self.lon_min_max[1]}')
            # print('XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX')

        # The three indexers share the dimension 'points', so each point gets its own nearest grid value
        # (pointwise selection) and every variable needs only one lookup.
        lat_points = xr.DataArray(np.asarray(lats, dtype=float), dims='points')
        lon_points = xr.DataArray(np.asarray(lons, dtype=float), dims='points')
        time_points = xr.DataArray(np.asarray(time, dtype='datetime64[ns]'), dims='points')

        def lookup(name, height=None, depth=None):
            values = self.approx_weather(weather_data[name], lat_points, lon_points, time_points, height, depth)
            return values.astype('float32')

        ship_params.wave_direction = lookup('VMDR') * u.radian
        ship_params.wave_period = lookup('VTPK') * u.second
        ship_params.wave_height = lookup('VHM0') * u.meter
        ship_params.u_wind_speed = lookup('u-component_of_wind_height_above_ground', height=10) * u.meter / u.second
        ship_params.v_wind_speed = lookup('v-component_of_wind_height_above_ground', height=10) * u.meter / u.second
        ship_params.v_currents = lookup('vtotal', depth=0.5) * u.meter / u.second
        ship_params.u_currents = lookup('utotal', depth=0.5) * u.meter / u.second
        ship_params.pressure = lookup('Pressure_reduced_to_MSL_msl') * u.kg / (u.meter * u.second ** 2)
        ship_params.air_temperature = lookup('Temperature_surface') * u.Kelvin
        ship_params.air_temperature = ship_params.air_temperature.to(u.deg_C, equivalencies=u.temperature())
        ship_params.salinity = lookup('so', depth=0.5) * 0.001 * u.dimensionless_unscaled
        ship_params.water_temperature = lookup('thetao', depth=0.5) * u.deg_C

        return ship_params

    def approx_weather(self, var, lats, lons, time, height=None, depth=None):
        """Return the values of a weather variable at the grid points nearest to the given positions and times.

        ``lats``, ``lons`` and ``time`` are either single values or `xarray.DataArray` objects that share one
        dimension. In the latter case, each point gets its own nearest grid value, so many points can be looked up
        in one call. Missing values are returned as 0.

        :param var: weather variable to look up.
        :type var: xarray.DataArray
        :param lats: latitudes.
        :type lats: float or xarray.DataArray
        :param lons: longitudes.
        :type lons: float or xarray.DataArray
        :param time: times.
        :type time: datetime-like or xarray.DataArray
        :param height: height above ground in metres, for variables that have this dimension.
        :type height: float, optional
        :param depth: depth in metres, for variables that have this dimension.
        :type depth: float, optional
        :return: values at the nearest grid points.
        :rtype: numpy.ndarray
        """

        # self.check_value_in_range(lats, lons, time)

        ship_var = var.sel(latitude=lats, longitude=lons, time=time, method='nearest', drop=False)
        if height:
            ship_var = ship_var.sel(height_above_ground=height, method='nearest', drop=False)
        if depth:
            ship_var = ship_var.sel(depth=depth, method='nearest', drop=False)
        ship_var = ship_var.fillna(0).to_numpy()

        return ship_var

    def load_data(self):
        """Optional hook to (re)load vessel-specific data.

        Child classes may implement this to load auxiliary data (e.g. lookup
        tables) required for power/fuel computations.
        """
        return None

    def check_data_meaningful(self):
        """
        This is an optional method to check if default boat variables have been changed into meaningful values.
        It can be implemented in Child classes.
        """
        pass


class ConstantFuelBoat(Boat):
    fuel_rate: float  # dummy value for fuel_rate that is returned

    def __init__(self, ship_config: ShipConfig):
        super().__init__(ship_config)

        # mandatory variables
        self.fuel_rate = ship_config.BOAT_FUEL_RATE * u.kg / u.second

    def print_init(self):
        logger.info(form.get_log_step('boat fuel rate' + str(self.fuel_rate), 1))
        form.print_line()

    def get_ship_parameters(self, courses, lats, lons, time, speed, unique_coords=False):
        debug = False
        n_requests = len(courses)

        dummy_array = np.full(n_requests, -99)
        fuel_array = np.full(n_requests, self.fuel_rate)

        ship_params = ShipParams(
            fuel_rate=fuel_array * u.kg / u.s,
            power=dummy_array * u.Watt,
            rpm=dummy_array * u.Hz,
            speed=dummy_array * u.meter / u.second,
            r_wind=dummy_array * u.N,
            r_calm=dummy_array * u.N,
            r_waves=dummy_array * u.N,
            r_shallow=dummy_array * u.N,
            r_roughness=dummy_array * u.N,
            wave_height=dummy_array * u.meter,
            wave_direction=dummy_array * u.radian,
            wave_period=dummy_array * u.second,
            u_currents=dummy_array * u.meter / u.second,
            v_currents=dummy_array * u.meter / u.second,
            u_wind_speed=dummy_array * u.meter / u.second,
            v_wind_speed=dummy_array * u.meter / u.second,
            pressure=dummy_array * u.kg / u.meter / u.second ** 2,
            air_temperature=dummy_array * u.deg_C,
            salinity=dummy_array * u.dimensionless_unscaled,
            water_temperature=dummy_array * u.deg_C,
            status=dummy_array,
            message=np.full(n_requests, "")
        )

        if (debug):
            ship_params.print()
            form.print_step('fuel result' + str(ship_params.get_fuel_rate()))

        return ship_params
