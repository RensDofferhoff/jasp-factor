import QtQuick
import JASP.Module

Description
{
	name		: "jaspFactorNeo"
	title		: qsTr("Factor (NEO)")
	description	: qsTr("Explore hidden structure in the data")
	version		: "0.1.0"
	author		: "JASP Team"
	maintainer	: "JASP Team <info@jasp-stats.org>"
	website		: "jasp-stats.org"
	license		: "GPL (>= 2)"
	icon		: "analysis-classical-sem.svg"
	hasWrappers	: false
	preloadData	: false

	Analysis
	{
		title:	qsTr("Number of Factors/Components")
		func:	"numberOfFactors"
	}

	Analysis
	{
		title:	qsTr("Principal Component Analysis")
		func:	"principalComponentAnalysis"
	}

	Analysis
	{
		title:	qsTr("Exploratory Factor Analysis")
		func:	"exploratoryFactorAnalysis"
	}

	Analysis
	{
		title:	qsTr("Confirmatory Factor Analysis")
		func:	"confirmatoryFactorAnalysis"
	}

	Analysis
	{
		title:	qsTr("Latent Class Analysis")
		func:	"latentClassAnalysis"
	}
}
