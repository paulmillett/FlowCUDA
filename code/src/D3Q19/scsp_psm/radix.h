# ifndef RADIX_H
# define RADIX_H



// --------------------------------------------------------
// struct that defines radix-sort data for fast neighbor
// searching:
// --------------------------------------------------------

struct radixdata_psm {
	int nCells;
	int nncells;
	int cellMax;
	int maxContactNbrs;
	int3 numCells;
	float sizeCells;
	int* particleCellIDs;
	int* particleIndices;
	int* cellStart;
	int* cellEnd;
	int* cellMap;
	int* newParticleIndices;
	int* contactPartnerID;
	float3* contactDeltaT;
};


# endif  // RADIX_H