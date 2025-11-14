import numpy as np

class VacancyDiffusionSimulator:
	"""
	Simulates vacancy-mediated diffusion on a 3D cubic lattice with PBC.
	
	Key data structures:
	- lattice: 3D array where lattice[i,j,k] = atom_id at that site (or -1 for vacancy)
	- vacancy_pos: (x,y,z) coordinates of vacancy
	- displacements: array of cumulative displacements indexed by atom_id
	"""
	
	def __init__(self, size: tuple[int, int, int] = (10, 10, 10)):
		"""Initialise lattice with vacancy at origin."""
		self.size = np.array(size)
		self.n_sites = np.prod(size)
		
		# Fill lattice with atom IDs 0 to n_sites-1
		self.lattice = np.arange(self.n_sites).reshape(size)
		
		# Place vacancy at origin
		self.vacancy_pos = (0, 0, 0)
		self.vacancy_id = self.lattice[0, 0, 0]  # Remember which ID was the vacancy
		self.lattice[0, 0, 0] = -1
		
		# Track cumulative displacements (indexed by original atom ID)
		self.displacements = np.zeros((self.n_sites, 3))
		
	def step(self):
		"""Perform one vacancy hop."""
		# Define the 6 possible moves
		moves = np.array([[1,0,0], [-1,0,0], [0,1,0], [0,-1,0], [0,0,1], [0,0,-1]])
		
		# Choose random direction
		direction_idx = np.random.randint(6)
		vacancy_move = moves[direction_idx]
		
		# Find neighbour position (with PBC wrapping)
		atom_pos = tuple((self.vacancy_pos + vacancy_move) % self.size)
		
		# Get atom ID at this position
		atom_id = self.lattice[atom_pos]
		
		# Atom moves in opposite direction to vacancy
		atom_displacement = -vacancy_move
		self.displacements[atom_id] += atom_displacement
		
		# Swap atom and vacancy
		self.lattice[self.vacancy_pos] = atom_id
		self.lattice[atom_pos] = -1
		self.vacancy_pos = atom_pos
		
	def run(self, n_steps: int) -> np.ndarray:
		"""
		Run simulation and return cumulative displacements.
		
		Returns:
			(n_atoms, n_steps + 1, 3) array matching random walk format
		"""
		# Create mask for actual atoms (exclude the original vacancy position)
		atom_mask = np.ones(self.n_sites, dtype=bool)
		atom_mask[self.vacancy_id] = False
		
		trajectory = np.zeros((self.n_sites - 1, n_steps + 1, 3))
		
		for t in range(1, n_steps + 1):
			self.step()
			trajectory[:, t, :] = self.displacements[atom_mask]
			
		return trajectory


def generate_vacancy_diffusion_ensemble(n_steps: int, 
									   lattice_size: tuple = (10, 10, 10),
									   scale_factor: float = np.sqrt(6)) -> np.ndarray:
	"""
	Generate vacancy diffusion trajectory with same format as random walks.
	
	Args:
		n_steps: Number of simulation steps
		lattice_size: (nx, ny, nz) dimensions of cubic lattice
		scale_factor: Scaling factor for displacements (default sqrt(6) to match random walks)
	
	Returns:
		trajectory: (n_atoms, n_steps + 1, 3) 
				   Cumulative displacements from origin, scaled.
				   Directly compatible with calculate_msd_* functions.
	"""
	simulator = VacancyDiffusionSimulator(lattice_size)
	trajectory = simulator.run(n_steps)
	return trajectory * scale_factor